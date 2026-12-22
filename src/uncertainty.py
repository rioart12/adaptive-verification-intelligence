"""Uncertainty estimation signals: token entropy, sampling disagreement, verifier disagreement."""
import re
import numpy as np
import torch
import logging
from typing import List, Dict, Optional, Any

from src.verifiers import VerificationResult

logger = logging.getLogger(__name__)


try:
    import Levenshtein
    def _calc_str_distance(s1: str, s2: str) -> float:
        max_len = max(len(s1), len(s2), 1)
        return float(Levenshtein.distance(s1, s2) / max_len)
except ImportError:
    from difflib import SequenceMatcher
    def _calc_str_distance(s1: str, s2: str) -> float:
        # Standard library difflib (zero dependencies)
        return float(1.0 - SequenceMatcher(None, s1, s2).ratio())

class UncertaintyEstimator:
    def __init__(self, weights=None):
        self.weights = weights or {'token_entropy': 0.3, 'sampling': 0.3, 'verifier': 0.2, 'risk': 0.2}
    
    @staticmethod
    def token_entropy(logits: Optional[torch.Tensor]) -> float:
        '''Mean token-level entropy from generation logits.'''
        if logits is None:
            return 0.5  # maximum uncertainty
        probs = torch.softmax(logits, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-9), dim=-1)
        return float(torch.mean(entropy).item())
    
    @staticmethod
    def sampling_disagreement(samples: List[str]) -> float:
        '''Disagreement among multiple code samples.'''
        if len(samples) <= 1:
            return 0.5
            
        distances = []
        for i in range(len(samples)):
            for j in range(i+1, len(samples)):
                distances.append(_calc_str_distance(samples[i], samples[j]))
        return float(np.mean(distances)) if distances else 0.0
    
    @staticmethod
    def verifier_disagreement(results: List[Any]) -> float:
        '''Disagreement among verifier outcomes.'''
        if len(results) <= 1:
            return 0.5
            
        counts = {"PASS": 0, "FAIL": 0, "UNKNOWN": 0}
        for r in results:
            if r.status in counts:
                counts[r.status] += 1
                
        total = sum(counts.values())
        if total == 0:
            return 0.5
            
        probs = [c/total for c in counts.values() if c > 0]
        entropy = -sum(p * np.log(p) for p in probs) / np.log(3) # normalize max entropy
        return float(entropy)
    
    def composite(self, signals: Dict[str, float]) -> float:
        '''Weighted composite uncertainty.'''
        score = 0.0
        total_w = 0.0
        for k, v in signals.items():
            if k in self.weights:
                score += v * self.weights[k]
                total_w += self.weights[k]
        return score / total_w if total_w > 0 else 0.5

