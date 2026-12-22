"""State representation for sequential verification MDP."""
import re
import hashlib
import numpy as np
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from src.verifiers import VerificationAction, VerificationResult

logger = logging.getLogger(__name__)


import hashlib

def compute_code_complexity(code: str) -> float:
    '''Use simple heuristic (count branches, loops) for normalized complexity.'''
    branches = len(re.findall(r'\b(if|for|while|switch|case|catch)\b', code))
    return min(1.0, branches / 20.0)

def normalize_code_length(code: str, max_lines: int = 500) -> float:
    '''Normalize line count.'''
    lines = len(code.split('\n'))
    return min(1.0, lines / max_lines)

@dataclass
class VerificationState:
    '''State representation for the verification MDP.'''
    cwe: str = "Unknown"
    risk_score: float = 0.0
    uncertainty: float = 0.5
    code_complexity: float = 0.0
    code_length: float = 0.0
    cwe_encoded: np.ndarray = field(default_factory=lambda: np.zeros(8))
    compilation_status: float = 0.0
    test_pass_ratio: float = 0.0
    security_findings_count: float = 0.0
    critical_findings: float = 0.0
    verifier_history: np.ndarray = field(default_factory=lambda: np.zeros(5))  # 5 verifiers
    verifier_results: np.ndarray = field(default_factory=lambda: np.zeros(5))
    remaining_budget: float = 1.0
    estimated_next_cost: float = 0.0
    repair_count: float = 0.0
    previous_action: int = -1
    
    def to_vector(self) -> np.ndarray:
        '''Flatten to numpy vector.'''
        action_onehot = np.zeros(7)  # 7 actions
        if 0 <= self.previous_action < 7:
            action_onehot[self.previous_action] = 1.0
        return np.concatenate([
            [self.risk_score, self.uncertainty, self.code_complexity, self.code_length],
            self.cwe_encoded,
            [self.compilation_status, self.test_pass_ratio, self.security_findings_count, self.critical_findings],
            self.verifier_history,
            self.verifier_results,
            [self.remaining_budget, self.estimated_next_cost, self.repair_count],
            action_onehot
        ])
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert state to a structured JSON-serializable dictionary."""
        return {
            'cwe': self.cwe,
            'risk_score': float(self.risk_score),
            'uncertainty': float(self.uncertainty),
            'code_complexity': float(self.code_complexity),
            'code_length': float(self.code_length),
            'compilation_status': float(self.compilation_status),
            'test_pass_ratio': float(self.test_pass_ratio),
            'security_findings_count': float(self.security_findings_count),
            'critical_findings': float(self.critical_findings),
            'remaining_budget': float(self.remaining_budget),
            'repair_count': float(self.repair_count),
            'previous_action': int(self.previous_action)
        }
    
    @staticmethod
    def vector_dim() -> int:
        return 4 + 8 + 4 + 5 + 5 + 3 + 7  # = 36
    
    @staticmethod
    def encode_cwe(cwe: str, dim: int = 8) -> np.ndarray:
        '''Hash-based CWE encoding.'''
        hash_val = int(hashlib.md5(cwe.encode()).hexdigest()[:8], 16)
        binary_str = bin(hash_val)[2:].zfill(dim)
        return np.array([int(b) for b in binary_str[-dim:]], dtype=np.float32)
    
    def update_from_result(self, result: Any, action: Any):
        '''Update state based on verification result.'''
        action_val = action.value if hasattr(action, 'value') else str(action)
        actions_list = ["SAST", "UNIT_TEST", "CODEQL", "ESBMC", "FUZZING", "REPAIR", "STOP"]
        action_idx = actions_list.index(action_val) if action_val in actions_list else -1
        
        if 0 <= action_idx < 5:
            self.verifier_history[action_idx] = 1.0
            status = getattr(result, 'status', '')
            self.verifier_results[action_idx] = 1.0 if status == "PASS" else -1.0
        
        # update findings count
        findings = getattr(result, 'security_findings', [])
        self.security_findings_count = min(1.0, len(findings) / 10.0)
        
        # critical findings
        crit = sum(1 for f in findings if getattr(f, 'severity', '') in ["HIGH", "CRITICAL"])
        self.critical_findings = min(1.0, crit / 5.0)
        self.previous_action = action_idx

# Test state representation
state = VerificationState()
state.cwe_encoded = VerificationState.encode_cwe("CWE-79")
state_vector = state.to_vector()
print(f"State vector dimension: {VerificationState.vector_dim()} (Actual: {len(state_vector)})")

