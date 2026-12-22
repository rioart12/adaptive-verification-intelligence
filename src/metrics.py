"""Comprehensive evaluation metrics: Security, Functional, Joint (SecurePass@K), Efficiency, Policy."""
import numpy as np
import logging
from typing import List, Dict, Any, Optional

from src.dataset import CodeSample
from src.pipeline import MethodResult

logger = logging.getLogger(__name__)

class MetricsCalculator:
    """Compute all evaluation metrics from experiment results."""
    
    @staticmethod
    def compute_security_metrics(results: MethodResult, dataset: List) -> Dict:
        """Compute security metrics."""
        vuln_count = sum(1 for res in results.sample_results if res.final_security_status == 'VULNERABLE')
        total_samples = len(results.sample_results) if len(results.sample_results) > 0 else 1
        return {
            'vulnerability_rate': vuln_count / total_samples,
            'detection_rate': 0.0, # Placeholder
            'precision': 0.0,      # Placeholder
            'recall': 0.0,         # Placeholder
            'f1': 0.0,             # Placeholder
        }
    
    @staticmethod
    def compute_functional_metrics(results: MethodResult) -> Dict:
        """Compute functional correctness metrics."""
        pass_count = sum(1 for res in results.sample_results if res.final_functional_status == 'PASS')
        total_samples = len(results.sample_results) if len(results.sample_results) > 0 else 1
        return {
            'pass_rate': pass_count / total_samples
        }
    
    @staticmethod
    def compute_joint_metrics(results: MethodResult, dataset: List) -> Dict:
        """Compute joint security-functional metrics."""
        secure_pass_count = sum(1 for res in results.sample_results if res.final_security_status == 'SECURE' and res.final_functional_status == 'PASS')
        total_samples = len(results.sample_results) if len(results.sample_results) > 0 else 1
        return {
            'secure_pass_rate': secure_pass_count / total_samples
        }
    
    @staticmethod
    def compute_efficiency_metrics(results: MethodResult) -> Dict:
        """Compute efficiency metrics."""
        total_cost = sum(res.total_cost for res in results.sample_results)
        total_samples = len(results.sample_results) if len(results.sample_results) > 0 else 1
        return {
            'mean_cost': total_cost / total_samples
        }
    
    @staticmethod
    def compute_policy_metrics(results: MethodResult) -> Dict:
        """Compute policy-specific metrics."""
        return {}
    
    @staticmethod
    def compute_all(results: MethodResult, dataset: List) -> Dict:
        """Compute all metrics."""
        metrics = {}
        metrics['security'] = MetricsCalculator.compute_security_metrics(results, dataset)
        metrics['functional'] = MetricsCalculator.compute_functional_metrics(results)
        metrics['joint'] = MetricsCalculator.compute_joint_metrics(results, dataset)
        metrics['efficiency'] = MetricsCalculator.compute_efficiency_metrics(results)
        metrics['policy'] = MetricsCalculator.compute_policy_metrics(results)
        return metrics
    
    @staticmethod
    def pass_at_k(n: int, c: int, k: int) -> float:
        """Unbiased estimator for Pass@k (Chen et al., 2021).
        n: total samples, c: correct samples, k: k value."""
        if n - c < k:
            return 1.0
        return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))

