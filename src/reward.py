"""Multi-objective reward calculation balancing security, functionality, information, and cost."""
import logging
from typing import List, Dict, Any, Optional

from src.verifiers import VerificationAction, VerificationResult
from src.state import VerificationState
from src.budget import BudgetManager
from src.config import ExperimentConfig

logger = logging.getLogger(__name__)

class RewardCalculator:
    """Computes per-step reward for the verification MDP."""
    def __init__(self, config: ExperimentConfig):
        self.lambda_s = config.reward_lambda_s
        self.lambda_f = config.reward_lambda_f
        self.lambda_i = config.reward_lambda_i
        self.lambda_c = config.reward_lambda_c
        self.lambda_r = config.reward_lambda_r
        self.reward_log = []
    
    def compute(self, state_before: VerificationState, state_after: VerificationState,
                action: VerificationAction, result: Any,
                budget_manager: BudgetManager) -> float:
        """Compute reward for a verification step, including explicit REPAIR penalties/gains."""
        # Check for ungrounded repair
        if action == VerificationAction.REPAIR:
            if hasattr(result, 'security_findings') and len(result.security_findings) == 0:
                reward = -1.0  # Heavy penalty for ungrounded repair without findings
                self.reward_log.append({'action': 'REPAIR', 'penalty': 'ungrounded', 'total_reward': reward})
                return reward
            if isinstance(result, dict) and result.get('reason') == 'ungrounded_repair':
                reward = -1.0
                self.reward_log.append({'action': 'REPAIR', 'penalty': 'ungrounded', 'total_reward': reward})
                return reward
            if getattr(result, 'success', False):
                reward = 1.0 - self.lambda_c * (2.0 / max(budget_manager.initial_budget, 1.0))
                self.reward_log.append({'action': 'REPAIR', 'success': True, 'total_reward': reward})
                return reward
            else:
                reward = -0.3 - self.lambda_c * (2.0 / max(budget_manager.initial_budget, 1.0))
                self.reward_log.append({'action': 'REPAIR', 'success': False, 'total_reward': reward})
                return reward

        # Security improvement
        delta_security = self._compute_security_delta(state_before, state_after, result)
        
        # Functional improvement
        delta_functional = state_after.test_pass_ratio - state_before.test_pass_ratio
        
        # Information gain
        info_gain = max(0, state_before.uncertainty - state_after.uncertainty)
        
        # Verification cost (normalized)
        cost_val = getattr(result, 'cost', 1.0)
        cost = cost_val / max(budget_manager.initial_budget, 1.0)
        
        # Redundancy
        redundancy = 1.0 if self._is_redundant(action, budget_manager) else 0.0
        
        reward = (self.lambda_s * delta_security
                 + self.lambda_f * delta_functional
                 + self.lambda_i * info_gain
                 - self.lambda_c * cost
                 - self.lambda_r * redundancy)
        
        # Log reward breakdown
        entry = {
            'action': action.value,
            'delta_security': delta_security,
            'delta_functional': delta_functional,
            'info_gain': info_gain,
            'cost': cost,
            'redundancy': redundancy,
            'total_reward': reward
        }
        self.reward_log.append(entry)
        return reward
    
    def _compute_security_delta(self, before: VerificationState, after: VerificationState, result: VerificationResult) -> float:
        """Calculate security delta based on status."""
        if result.status == 'FAIL' and len(result.security_findings) > 0:
            return 1.0  # Found real vulnerability
        elif result.status == 'PASS':
            return 0.5  # Confirmed safe
        elif result.status == 'TIMEOUT':
            return 0.0
        return 0.1  # Some information gained
    
    def _is_redundant(self, action: VerificationAction, budget_manager: BudgetManager) -> bool:
        """Check if action was recently redundant."""
        # Check if same action was already taken
        if len(budget_manager.action_history) <= 1:
            return False
        history = [h['action'] for h in budget_manager.action_history[:-1]]  # Exclude current
        return action.value in history
    
    def get_log(self) -> List[Dict]:
        """Retrieve step-wise reward log."""
        return self.reward_log
    
    def reset(self):
        """Reset reward log state."""
        self.reward_log = []
