"""Verification policies: Baselines (B0-B5) and OURS (LinUCB contextual bandit)."""
import random
import numpy as np
import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from enum import Enum

from src.verifiers import VerificationAction
from src.state import VerificationState
from src.risk import RAVERiskEstimator
from src.config import ExperimentConfig

logger = logging.getLogger(__name__)

class BasePolicy(ABC):
    """Abstract base class for all verification policies."""
    def __init__(self, name: str):
        self.name = name
        self.action_history = []
        self.last_selected_ucb: float = 0.0
        self.last_ucb_scores: Dict[str, float] = {}
    
    @abstractmethod
    def select_action(self, state: VerificationState, affordable_actions: List[VerificationAction]) -> VerificationAction:
        """Select the next verification action."""
        pass
    
    def update(self, state: VerificationState, action: VerificationAction, reward: float):
        """Update policy (default: no-op for non-learning policies)."""
        pass
    
    def reset(self):
        """Reset action history for a new episode."""
        self.action_history = []

class NoVerificationPolicy(BasePolicy):
    """Baseline 0: Performs no verification."""
    def __init__(self):
        super().__init__("B0_NoVerification")
        
    def select_action(self, state: VerificationState, affordable_actions: List[VerificationAction]) -> VerificationAction:
        """Always returns STOP."""
        return VerificationAction.STOP

class FixedPipelinePolicy(BasePolicy):
    """Baseline 1: Executes a fixed pipeline of verifiers."""
    def __init__(self):
        super().__init__("B1_FixedPipeline")
        self.pipeline = [VerificationAction.SAST, VerificationAction.UNIT_TEST]
        self.step = 0
        
    def select_action(self, state: VerificationState, affordable_actions: List[VerificationAction]) -> VerificationAction:
        """Selects the next action in the fixed pipeline if affordable."""
        if self.step < len(self.pipeline) and self.pipeline[self.step] in affordable_actions:
            action = self.pipeline[self.step]
            self.step += 1
            return action
        return VerificationAction.STOP
        
    def reset(self):
        """Reset pipeline execution step."""
        super().reset()
        self.step = 0

class RAVEPolicy(BasePolicy):
    """[REIMPLEMENTED] RAVE-Code Risk Priority Score routing.
    Reference: Alharby & Alssaiari, CMC 2026.
    Tier 1 (RPS < 0.4): SAST only
    Tier 2 (0.4 <= RPS < 0.7): SAST + standard ESBMC
    Tier 3 (RPS >= 0.7): SAST + deep CWE-conditioned ESBMC
    """
    def __init__(self, risk_estimator: RAVERiskEstimator, config: ExperimentConfig):
        super().__init__("B2_RAVE")
        self.risk_estimator = risk_estimator
        self.config = config
        self.step = 0
        self.current_tier = 1
    
    def select_action(self, state: VerificationState, affordable_actions: List[VerificationAction]) -> VerificationAction:
        """Routes to verification sequence based on initial risk tier."""
        if self.step == 0:
            cwe_val = getattr(state, 'cwe', 'CWE-79')
            if hasattr(self.risk_estimator, 'estimate_risk'):
                risk_score = self.risk_estimator.estimate_risk(cwe_val)
            elif hasattr(self.risk_estimator, 'estimate'):
                risk_score = self.risk_estimator.estimate(cwe_val).get('risk_score', 0.5)
            else:
                risk_score = getattr(state, 'risk_score', 0.5)
            if risk_score < 0.4:
                self.current_tier = 1
            elif risk_score < 0.7:
                self.current_tier = 2
            else:
                self.current_tier = 3
                
        self.step += 1
        
        # Route logic based on tier
        if self.step == 1:
            return VerificationAction.SAST if VerificationAction.SAST in affordable_actions else VerificationAction.STOP
            
        if self.current_tier >= 2 and self.step == 2:
            return VerificationAction.ESBMC if VerificationAction.ESBMC in affordable_actions else VerificationAction.STOP
            
        if self.current_tier == 3 and self.step == 3:
            return VerificationAction.UNIT_TEST if VerificationAction.UNIT_TEST in affordable_actions else VerificationAction.STOP
            
        return VerificationAction.STOP
    
    def reset(self):
        """Reset tier logic state."""
        super().reset()
        self.step = 0
        self.current_tier = 1

class RandomPolicy(BasePolicy):
    """Baseline 3: Selects a random affordable verification action."""
    def __init__(self):
        super().__init__("B3_Random")
        
    def select_action(self, state: VerificationState, affordable_actions: List[VerificationAction]) -> VerificationAction:
        """Random choice from affordable actions (excluding STOP if possible)."""
        active_options = [a for a in affordable_actions if a != VerificationAction.STOP]
        if not active_options:
            return VerificationAction.STOP
        # Chance to naturally stop early
        if np.random.random() < 0.1:
             return VerificationAction.STOP
        return np.random.choice(active_options)

class RiskBasedPolicy(BasePolicy):
    '''Baseline 5: Selects verifiers based on risk thresholds.'''
    def __init__(self, threshold_low: float = 0.35, threshold_high: float = 0.70):
        super().__init__("B5_RiskBased")
        self.threshold_low = threshold_low
        self.threshold_high = threshold_high
        
    def select_action(self, state: VerificationState, affordable_actions: List[VerificationAction]) -> VerificationAction:
        '''Action selection based on calibrated risk thresholding.
        threshold_low is calibrated strictly on training/validation data (theta=0.35).
        '''
        risk = getattr(state, 'risk_score', getattr(state, 'estimated_risk', 0.0))
        if risk > self.threshold_high:
            for a in [VerificationAction.ESBMC, VerificationAction.CODEQL, VerificationAction.SAST]:
                if a in affordable_actions: return a
        elif risk >= self.threshold_low:
            for a in [VerificationAction.SAST, VerificationAction.UNIT_TEST]:
                if a in affordable_actions: return a
        else:
            if VerificationAction.UNIT_TEST in affordable_actions:
                 return VerificationAction.UNIT_TEST
        return VerificationAction.STOP

class UncertaintyBasedPolicy(BasePolicy):
    """Baseline 6: Selects verifiers based on epistemic uncertainty thresholds."""
    def __init__(self):
        super().__init__("B6_UncertaintyBased")
        
    def select_action(self, state: VerificationState, affordable_actions: List[VerificationAction]) -> VerificationAction:
        """Action selection based on uncertainty thresholding."""
        if getattr(state, 'uncertainty', 0) > 0.7:
            for a in [VerificationAction.ESBMC, VerificationAction.CODEQL]:
                if a in affordable_actions: return a
        elif getattr(state, 'uncertainty', 0) > 0.4:
            for a in [VerificationAction.SAST, VerificationAction.UNIT_TEST]:
                if a in affordable_actions: return a
        else:
             return VerificationAction.STOP
        return VerificationAction.STOP

class LinUCBPolicy(BasePolicy):
    """Disjoint LinUCB contextual bandit for adaptive verification selection.
    
    Each arm (verification action) maintains its own linear model.
    The policy selects the action with the highest Upper Confidence Bound
    based on the current state context.
    """
    def __init__(self, n_features: int = None, alpha: float = 1.0):
        super().__init__("OURS_Adaptive")
        self.n_features = n_features or VerificationState.vector_dim()
        self.alpha = alpha
        self.actions = [a for a in VerificationAction if a != VerificationAction.STOP]
        self.n_arms = len(self.actions)
        
        # LinUCB parameters: A_a (d x d), b_a (d x 1) for each arm
        self.A = {a: np.identity(self.n_features) for a in self.actions}
        self.b = {a: np.zeros((self.n_features, 1)) for a in self.actions}
        self.update_count = 0
    
    def get_ucb_scores(self, state: VerificationState, affordable_actions: List[VerificationAction]) -> Dict[str, float]:
        """Calculate Upper Confidence Bound scores for all affordable actions."""
        x = state.to_vector().reshape(-1, 1)
        scores = {}
        for action in self.actions:
            if action not in affordable_actions:
                continue
            A_inv = np.linalg.inv(self.A[action])
            theta = A_inv @ self.b[action]
            mean = float((theta.T @ x).item())
            var = float((x.T @ A_inv @ x).item())
            ucb = mean + self.alpha * np.sqrt(max(0.0, var))
            scores[action.value] = float(ucb)
        return scores

    def select_action(self, state: VerificationState, affordable_actions: List[VerificationAction]) -> VerificationAction:
        """Select action using LinUCB with budget-aware masking."""
        self.last_ucb_scores = self.get_ucb_scores(state, affordable_actions)
        
        best_action = VerificationAction.STOP
        best_ucb = float('-inf')
        
        for action in self.actions:
            if action not in affordable_actions:
                continue
            ucb = self.last_ucb_scores.get(action.value, float('-inf'))
            if ucb > best_ucb:
                best_ucb = ucb
                best_action = action
        
        # If no action beats -inf (all unaffordable), STOP
        if best_ucb == float('-inf'):
            self.last_selected_ucb = 0.0
            return VerificationAction.STOP
        
        self.last_selected_ucb = best_ucb
        self.action_history.append(best_action)
        return best_action
    
    def update(self, state: VerificationState, action: VerificationAction, reward: float):
        """Update LinUCB model for the selected arm."""
        if action == VerificationAction.STOP:
            return
        x = state.to_vector().reshape(-1, 1)
        self.A[action] += x @ x.T
        self.b[action] += reward * x
        self.update_count += 1
    
    def reset(self):
        """Reset action history but keep learned parameters."""
        super().reset()
    
    def reset_full(self):
        """Full reset including learned parameters."""
        self.reset()
        self.A = {a: np.identity(self.n_features) for a in self.actions}
        self.b = {a: np.zeros((self.n_features, 1)) for a in self.actions}
        self.update_count = 0
