"""Budget management and cost tracking for verification actions."""
import logging
from typing import List, Dict, Any, Optional

from src.verifiers import VerificationAction

logger = logging.getLogger(__name__)

class BudgetManager:
    """Manages verification budget for a single code sample."""
    def __init__(self, budget: float, verifier_costs: Dict[str, float]):
        self.initial_budget = budget
        self.remaining_budget = budget
        self.verifier_costs = verifier_costs
        self.total_calls = 0
        self.total_cost = 0.0
        self.action_history = []
        self.redundant_actions = 0
        self._seen_actions = set()  # track unique (action, code_hash) pairs
    
    def can_afford(self, action: VerificationAction) -> bool:
        """Check if an action is affordable."""
        cost = self.verifier_costs.get(action.value, 0)
        return cost <= self.remaining_budget
    
    def get_affordable_actions(self) -> List[VerificationAction]:
        """Return list of actions within remaining budget."""
        affordable = []
        for action in VerificationAction:
            if action == VerificationAction.STOP:
                affordable.append(action)  # STOP is always affordable
            elif self.can_afford(action):
                affordable.append(action)
        return affordable
    
    def consume(self, action: VerificationAction, code_hash: str = ""):
        """Consume budget for an action."""
        cost = self.verifier_costs.get(action.value, 0)
        self.remaining_budget -= cost
        self.total_cost += cost
        self.total_calls += 1
        
        action_key = (action.value, code_hash)
        if action_key in self._seen_actions:
            self.redundant_actions += 1
        self._seen_actions.add(action_key)
        
        self.action_history.append({
            'action': action.value,
            'cost': cost,
            'remaining': self.remaining_budget,
            'is_redundant': action_key in self._seen_actions
        })
    
    def reset(self, budget: Optional[float] = None):
        """Reset budget constraints."""
        self.remaining_budget = budget or self.initial_budget
        self.total_calls = 0
        self.total_cost = 0.0
        self.action_history = []
        self.redundant_actions = 0
        self._seen_actions = set()
    
    def get_summary(self) -> Dict:
        """Return summary of budget usage."""
        return {
            'initial_budget': self.initial_budget,
            'remaining_budget': self.remaining_budget,
            'total_calls': self.total_calls,
            'total_cost': self.total_cost,
            'budget_utilization': self.total_cost / max(self.initial_budget, 1e-8),
            'redundant_actions': self.redundant_actions,
            'action_history': self.action_history
        }
