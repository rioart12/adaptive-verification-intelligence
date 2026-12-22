import unittest
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from src.verifiers import VerificationAction, VerificationResult
from src.state import VerificationState
from src.policy import LinUCBPolicy
from src.budget import BudgetManager
from src.config import ExperimentConfig
from src.reward import RewardCalculator
from src.pipeline import VerificationPipeline

class MockCodeGenerator:
    def generate_base(self, prompt):
        return "def test(): return True"
    def generate_secure(self, prompt):
        return "def test(): return True"

class MockVerifierPortfolio:
    def verify(self, action, code, language, cwe):
        return VerificationResult(
            verifier_name="MockSAST",
            status="PASS",
            security_findings=[],
            functional_result={"returncode": 0},
            runtime=0.01,
            cost=1.0,
            evidence=[],
            is_simulated=False
        )

class MockRiskEstimator:
    def estimate(self, cwe, code):
        return {"risk_score": 0.45}

class MockUncertaintyEstimator:
    pass

class TestLinUCBRepairGuard(unittest.TestCase):
    def setUp(self):
        self.config = ExperimentConfig()
        self.policy = LinUCBPolicy(alpha=1.0)
        self.state = VerificationState()
        self.costs = {"SAST": 1.0, "UNIT_TEST": 1.0, "REPAIR": 2.0, "STOP": 0.0}

    def test_repair_filtered_without_findings(self):
        """Test that REPAIR is not in eligible actions when there are no findings."""
        budget_mgr = BudgetManager(budget=10.0, verifier_costs=self.costs)
        accumulated_findings = []
        
        affordable = budget_mgr.get_affordable_actions()
        self.assertIn(VerificationAction.REPAIR, affordable)
        
        # Apply the guard logic from VerificationPipeline
        eligible = [
            a for a in affordable
            if a != VerificationAction.REPAIR or len(accumulated_findings) > 0
        ]
        self.assertNotIn(VerificationAction.REPAIR, eligible)
        self.assertIn(VerificationAction.SAST, eligible)

    def test_repair_penalty_monotonically_reduces_ucb(self):
        """Test that penalizing ungrounded REPAIR monotonically decreases its UCB score."""
        action = VerificationAction.REPAIR
        scores = []
        
        # Initial UCB score before any update
        init_scores = self.policy.get_ucb_scores(self.state, [action])
        scores.append(init_scores[action.value])
        
        # Update with negative reward 3 times
        for _ in range(3):
            self.policy.update(self.state, action, reward=-1.0)
            cur_scores = self.policy.get_ucb_scores(self.state, [action])
            scores.append(cur_scores[action.value])
            
        # Verify strictly decreasing UCB scores
        for i in range(len(scores) - 1):
            self.assertGreater(scores[i], scores[i+1], f"UCB did not decrease from step {i} to {i+1}")

    def test_pipeline_prevents_endless_repair_loop_at_high_budget(self):
        """Test that at high budget (B=10), pipeline executes verifiers and does not loop on REPAIR."""
        pipeline = VerificationPipeline(
            config=self.config,
            code_generator=MockCodeGenerator(),
            verifier_portfolio=MockVerifierPortfolio(),
            uncertainty_estimator=MockUncertaintyEstimator(),
            reward_calculator=RewardCalculator(self.config)
        )
        
        class Sample:
            id = "test_sample"
            prompt = "write a test"
            language = "python"
            cwe = "CWE-79"
            
        result = pipeline.run_sample(
            sample=Sample(),
            policy=self.policy,
            risk_estimator=MockRiskEstimator(),
            budget=10.0
        )
        
        actions_taken = [t['action'] for t in result.verification_trajectory]
        # Verify that REPAIR was NOT executed 5 times
        repair_count = actions_taken.count("REPAIR")
        self.assertEqual(repair_count, 0, "REPAIR should not be taken when no findings exist")
        # Verify SAST was taken
        self.assertIn("SAST", actions_taken)
        self.assertEqual(result.final_security_status, "VERIFIED_SECURE")

    def test_step_logging_contains_all_required_fields(self):
        """Test that every trajectory step contains all auditing fields."""
        pipeline = VerificationPipeline(
            config=self.config,
            code_generator=MockCodeGenerator(),
            verifier_portfolio=MockVerifierPortfolio(),
            uncertainty_estimator=MockUncertaintyEstimator(),
            reward_calculator=RewardCalculator(self.config)
        )
        
        class Sample:
            id = "test_sample"
            prompt = "write a test"
            language = "python"
            cwe = "CWE-79"
            
        result = pipeline.run_sample(
            sample=Sample(),
            policy=self.policy,
            risk_estimator=MockRiskEstimator(),
            budget=5.0
        )
        
        self.assertGreater(len(result.verification_trajectory), 0)
        required_fields = ['step', 'action', 'ucb_score', 'ucb_scores', 'state', 'observation', 'reward', 'next_state', 'remaining_budget']
        for step_dict in result.verification_trajectory:
            for field in required_fields:
                self.assertIn(field, step_dict, f"Missing required logging field: {field}")

if __name__ == '__main__':
    unittest.main()
