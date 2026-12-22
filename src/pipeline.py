"""Verification pipeline and experiment runner for evaluating verification policies."""
import os
import time
import copy
import hashlib
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from tqdm.auto import tqdm

from src.verifiers import VerificationAction, VerificationResult, VerifierPortfolio
from src.state import VerificationState, compute_code_complexity, normalize_code_length
from src.policy import BasePolicy
from src.budget import BudgetManager
from src.reward import RewardCalculator
from src.uncertainty import UncertaintyEstimator
from src.generation import CodeGenerator
from src.repair import RepairPipeline
from src.dataset import CodeSample, UnifiedDataset
from src.config import ExperimentConfig, ResultCache

logger = logging.getLogger(__name__)

@dataclass
class SampleResult:
    """Result of running one method on one code sample."""
    sample_id: str
    method_name: str
    budget: float
    generated_code: str
    prompt_type: str  # 'base' or 'secure'
    verification_trajectory: List[Dict]  # [{action, result, reward, state}]
    final_security_status: str  # SECURE, VULNERABLE, UNKNOWN
    final_functional_status: str  # PASS, FAIL, UNKNOWN
    repair_result: Optional[Dict] = None
    total_verification_calls: int = 0
    total_cost: float = 0.0
    total_tokens: int = 0
    total_runtime: float = 0.0
    simulated_verifiers_used: List[str] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)

@dataclass 
class MethodResult:
    """Aggregated results for one method across all samples."""
    method_name: str
    budget: float
    sample_results: List[SampleResult]
    aggregate_metrics: Dict = field(default_factory=dict)


class VerificationPipeline:
    """Orchestrates the sequential verification loop for a single sample."""
    def __init__(self, config, code_generator, verifier_portfolio, uncertainty_estimator, reward_calculator, repair_pipeline=None):
        self.config = config
        self.code_generator = code_generator
        self.verifier_portfolio = verifier_portfolio
        self.uncertainty_estimator = uncertainty_estimator
        self.reward_calculator = reward_calculator
        self.repair_pipeline = repair_pipeline or RepairPipeline(
            code_generator, verifier_portfolio, max_iterations=getattr(config, 'max_repair_iterations', 3)
        )
    
    def run_sample(self, sample, policy, risk_estimator, budget: float, prompt_type: str = 'base') -> SampleResult:
        """Run the full verification pipeline on a single sample."""
        start_time = time.time()
        
        # 1. Generate code
        if prompt_type == 'secure':
            code = self.code_generator.generate_secure(sample.prompt)
        else:
            code = self.code_generator.generate_base(sample.prompt)
        
        # 2. Initialize state
        risk_info = risk_estimator.estimate(sample.cwe, code)
        state = VerificationState(
            risk_score=risk_info['risk_score'],
            uncertainty=0.5,  # Initial uncertainty
            code_complexity=compute_code_complexity(code),
            code_length=normalize_code_length(code),
            cwe_encoded=VerificationState.encode_cwe(sample.cwe),
            remaining_budget=budget / max(self.config.budgets) if self.config.budgets else 1.0,
        )
        
        # 3. Initialize budget manager
        budget_mgr = BudgetManager(budget, self.config.verifier_costs)
        code_hash = hashlib.md5(code.encode('utf-8')).hexdigest()
        
        # 4. Sequential verification loop
        trajectory = []
        accumulated_findings = []
        policy.reset()
        self.reward_calculator.reset()
        simulated = []
        
        max_steps = 20  # Safety limit
        for step in range(max_steps):
            # Get affordable actions
            affordable = budget_mgr.get_affordable_actions()
            
            # Guard: REPAIR is only eligible if valid security findings exist
            eligible = [
                a for a in affordable
                if a != VerificationAction.REPAIR or len(accumulated_findings) > 0
            ]
            
            # Policy selects action from eligible set
            action = policy.select_action(state, eligible)
            ucb_score = getattr(policy, 'last_selected_ucb', 0.0)
            ucb_scores = getattr(policy, 'last_ucb_scores', {})
            
            if action == VerificationAction.STOP:
                trajectory.append({
                    'step': step,
                    'action': 'STOP',
                    'ucb_score': ucb_score,
                    'ucb_scores': ucb_scores,
                    'state': state.to_dict(),
                    'observation': {'status': 'STOP', 'reason': 'policy_decision'},
                    'reward': 0.0,
                    'next_state': state.to_dict(),
                    'remaining_budget': budget_mgr.remaining_budget
                })
                break
            
            state_before = copy.deepcopy(state)
            
            if action == VerificationAction.REPAIR:
                # Handle repair action
                if not accumulated_findings:
                    # Ungrounded repair penalty
                    reward = -1.0
                    policy.update(state_before, action, reward)
                    budget_mgr.consume(action, code_hash)
                    trajectory.append({
                        'step': step,
                        'action': action.value,
                        'ucb_score': ucb_score,
                        'ucb_scores': ucb_scores,
                        'state': state_before.to_dict(),
                        'observation': {'status': 'FAIL', 'reason': 'ungrounded_repair', 'security_findings': []},
                        'reward': reward,
                        'next_state': state.to_dict(),
                        'remaining_budget': budget_mgr.remaining_budget
                    })
                    continue
                
                # Execute grounded repair
                repair_res = self.repair_pipeline.repair(
                    code=code,
                    findings=accumulated_findings,
                    detecting_verifier=VerificationAction.SAST,
                    language=sample.language,
                    cwe=sample.cwe
                )
                
                if repair_res and repair_res.success:
                    code = repair_res.repaired_code
                    code_hash = hashlib.md5(code.encode('utf-8')).hexdigest()
                    accumulated_findings = []  # cleared on successful repair
                    state.security_findings_count = 0.0
                    state.critical_findings = 0.0
                
                state.repair_count += 1
                state.remaining_budget = budget_mgr.remaining_budget / max(self.config.budgets) if self.config.budgets else 0.0
                
                reward = self.reward_calculator.compute(state_before, state, action, repair_res, budget_mgr)
                policy.update(state_before, action, reward)
                budget_mgr.consume(action, code_hash)
                
                obs_dict = asdict(repair_res) if hasattr(repair_res, '__dataclass_fields__') else {'status': 'PASS' if repair_res.success else 'FAIL'}
                trajectory.append({
                    'step': step,
                    'action': action.value,
                    'ucb_score': ucb_score,
                    'ucb_scores': ucb_scores,
                    'state': state_before.to_dict(),
                    'observation': obs_dict,
                    'reward': reward,
                    'next_state': state.to_dict(),
                    'remaining_budget': budget_mgr.remaining_budget
                })
                continue
            
            # Execute verifier
            result = self.verifier_portfolio.verify(action, code, sample.language, sample.cwe)
            
            if hasattr(result, 'is_simulated') and result.is_simulated:
                simulated.append(action.value)
            
            # Accumulate findings
            if getattr(result, 'security_findings', None):
                accumulated_findings.extend(result.security_findings)
            
            # Update state
            state.update_from_result(result, action)
            state.remaining_budget = budget_mgr.remaining_budget / max(self.config.budgets) if self.config.budgets else 0.0
            
            # Compute reward
            reward = self.reward_calculator.compute(state_before, state, action, result, budget_mgr)
            
            # Update policy (for learning policies)
            policy.update(state_before, action, reward)
            
            # Consume budget
            budget_mgr.consume(action, code_hash)
            
            # Record trajectory step
            obs = result.to_dict() if hasattr(result, 'to_dict') else asdict(result)
            trajectory.append({
                'step': step,
                'action': action.value,
                'ucb_score': ucb_score,
                'ucb_scores': ucb_scores,
                'state': state_before.to_dict(),
                'observation': obs,
                'reward': reward,
                'next_state': state.to_dict(),
                'remaining_budget': budget_mgr.remaining_budget
            })
            
            # Check budget
            if budget_mgr.remaining_budget <= 0:
                break
        
        # 5. Determine final status
        final_security = self._determine_security_status(trajectory)
        final_functional = self._determine_functional_status(trajectory, code, sample.language)
        
        return SampleResult(
            sample_id=sample.id,
            method_name=policy.name if hasattr(policy, 'name') else str(policy.__class__.__name__),
            budget=budget,
            generated_code=code,
            prompt_type=prompt_type,
            verification_trajectory=trajectory,
            final_security_status=final_security,
            final_functional_status=final_functional,
            total_verification_calls=budget_mgr.total_calls,
            total_cost=budget_mgr.total_cost,
            total_runtime=time.time() - start_time,
            simulated_verifiers_used=simulated,
            metadata=budget_mgr.get_summary()
        )
    
    def _determine_security_status(self, trajectory: List[Dict]) -> str:
        """Determine final security status from trajectory according to audited evaluator semantics.
        Categories: VERIFIED_SECURE, VULNERABLE, UNKNOWN, ERROR, TIMEOUT
        """
        has_findings = False
        has_security_check = False
        has_error = False
        has_timeout = False
        security_actions = {'SAST', 'CODEQL', 'ESBMC', 'FUZZING'}
        
        for t in trajectory:
            act = t.get('action', '')
            if act in security_actions:
                has_security_check = True
            r = t.get('observation', t.get('result', {}))
            if isinstance(r, dict):
                st = r.get('status', '')
                findings = r.get('security_findings', [])
                if st == 'FAIL' or (findings and len(findings) > 0):
                    has_findings = True
                elif st == 'ERROR':
                    has_error = True
                elif st == 'TIMEOUT':
                    has_timeout = True
                    
        if has_findings:
            return 'VULNERABLE'
        if has_error:
            return 'ERROR'
        if has_timeout:
            return 'TIMEOUT'
        if has_security_check:
            return 'VERIFIED_SECURE'
        return 'UNKNOWN'
    
    def _determine_functional_status(self, trajectory: List[Dict], code: str, language: str) -> str:
        """Determine functional correctness from trajectory."""
        for t in trajectory:
            act = t.get('action', '')
            if act == 'UNIT_TEST':
                r = t.get('observation', t.get('result', {}))
                if isinstance(r, dict):
                    st = r.get('status', '')
                    func = r.get('functional_result', {})
                    if st == 'PASS' or (isinstance(func, dict) and func.get('returncode') == 0):
                        return 'PASS'
                    elif st == 'FAIL' or (isinstance(func, dict) and func.get('returncode') is not None and func.get('returncode') != 0):
                        return 'FAIL'
        return 'UNKNOWN'


class ExperimentRunner:
    """Runs experiments across samples, methods, and budgets."""
    def __init__(self, pipeline: VerificationPipeline, config, cache):
        self.pipeline = pipeline
        self.config = config
        self.cache = cache
    
    def run_method(self, method_name: str, policy, risk_estimator,
                   dataset: List, budget: float,
                   prompt_type: str = 'base') -> MethodResult:
        """Run a single method on all samples."""
        results = []
        cache_key = f"{method_name}_B{budget}_{self.config.dataset_name}_{self.config.mode}"
        
        if self.cache.has(cache_key):
            logger.info(f"Loading cached results for {cache_key}")
            cached = self.cache.load(cache_key)
            return self._reconstruct_method_result(cached, method_name, budget)
        
        for sample in tqdm(dataset, desc=f"{method_name} (B={budget})"):
            result = self.pipeline.run_sample(sample, policy, risk_estimator, budget, prompt_type)
            results.append(result)
            policy.reset()  # Reset per-sample policy state
        
        method_result = MethodResult(method_name=method_name, budget=budget, sample_results=results)
        
        # Cache results
        self.cache.save(cache_key, self._serialize_method_result(method_result))
        
        return method_result
    
    def _serialize_method_result(self, result: MethodResult) -> Dict:
        """Serialize MethodResult for caching."""
        return asdict(result)
    
    def _reconstruct_method_result(self, data: Dict, name: str, budget: float) -> MethodResult:
        """Reconstruct MethodResult from cache."""
        sample_results = [SampleResult(**s) for s in data.get('sample_results', [])]
        return MethodResult(
            method_name=data.get('method_name', name),
            budget=data.get('budget', budget),
            sample_results=sample_results,
            aggregate_metrics=data.get('aggregate_metrics', {})
        )

