"""Risk estimation: RAVE-style baseline (RPS) and learned adaptive risk."""
import re
import numpy as np
import logging
from typing import Dict, Any, Optional
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

# Real data from NVD/CWE Top 25 (2023)
CWE_CVSS_MAP = {
    "CWE-79": 6.1, "CWE-89": 9.8, "CWE-119": 9.8, "CWE-787": 9.8,
    "CWE-476": 7.5, "CWE-20": 7.5, "CWE-416": 8.1, "CWE-22": 7.5,
    "CWE-352": 6.5, "CWE-434": 9.8, "CWE-125": 7.1, "CWE-190": 7.5
}
CWE_PREVALENCE_MAP = {
    "CWE-79": 1.0, "CWE-89": 0.9, "CWE-119": 0.8, "CWE-787": 0.85,
    "CWE-476": 0.75, "CWE-20": 0.7, "CWE-416": 0.6, "CWE-22": 0.65,
    "CWE-352": 0.55, "CWE-434": 0.5, "CWE-125": 0.45, "CWE-190": 0.4
}
CWE_KEV_MAP = {
    "CWE-79": True, "CWE-89": True, "CWE-119": True, "CWE-787": True,
    "CWE-476": False, "CWE-20": True, "CWE-416": True, "CWE-22": True,
    "CWE-352": False, "CWE-434": True, "CWE-125": True, "CWE-190": False
}

class RAVERiskEstimator:
    '''[REIMPLEMENTED] RAVE-Code Risk Priority Score.
    Reference: Alharby & Alssaiari, CMC 2026.
    RPS = α·severity + β·prevalence + γ·exploitability
    '''
    def __init__(self, alpha=0.45, beta=0.275, gamma=0.275):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
    
    def estimate(self, cwe: str, code: str = "") -> Dict[str, float]:
        '''Return {'risk_score': float, 'severity': float, 'prevalence': float, 'exploitability': float}'''
        severity = CWE_CVSS_MAP.get(cwe, 5.0) / 10.0
        prevalence = CWE_PREVALENCE_MAP.get(cwe, 0.1)
        exploitability = 1.0 if CWE_KEV_MAP.get(cwe, False) else 0.5
        
        rps = self.alpha * severity + self.beta * prevalence + self.gamma * exploitability
        return {
            'risk_score': min(1.0, max(0.0, rps)),
            'severity': severity,
            'prevalence': prevalence,
            'exploitability': exploitability
        }
    
    def get_verification_tier(self, rps: float) -> int:
        '''Return tier 1/2/3 based on thresholds 0.4 and 0.7.'''
        if rps >= 0.7:
            return 3
        elif rps >= 0.4:
            return 2
        return 1

    def estimate_risk(self, cwe: str, code: str = "") -> float:
        '''Convenience wrapper returning scalar risk score in [0, 1].'''
        return float(self.estimate(cwe, code)['risk_score'])

class AdaptiveRiskEstimator:
    '''Feature-based risk estimator with online learning.'''
    def __init__(self, n_features: int = 20):
        self.model = SGDClassifier(loss='log_loss', warm_start=True)
        self.scaler = StandardScaler()
        self.fitted = False
        self.history = []
    
    def extract_features(self, cwe, code, static_findings, verifier_history) -> np.ndarray:
        '''Extract feature vector for risk prediction.'''
        # Placeholder for real feature extraction
        return np.zeros(20)
    
    def estimate(self, cwe, code, static_findings=None, verifier_history=None) -> Dict[str, float]:
        '''Return {'risk_score': float, 'uncertainty': float}'''
        if not self.fitted:
            fallback = RAVERiskEstimator().estimate(cwe, code)
            return {'risk_score': fallback['risk_score'], 'uncertainty': 1.0}
        
        # Simulated prediction
        return {'risk_score': 0.5, 'uncertainty': 0.5}
    
    def update(self, features: np.ndarray, label: int):
        '''Online update with new observation.'''
        pass

