"""Rigorous paired statistical testing: McNemar test, bootstrap CI, Cohen effect sizes, Holm-Bonferroni."""
import numpy as np
import scipy.stats
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)

class StatisticalAnalyzer:
    """Statistical testing for experiment results."""
    
    @staticmethod
    def mcnemar_test(method_a_outcomes: List[bool], method_b_outcomes: List[bool]) -> Dict:
        """McNemar's test for paired binary outcomes.
        
        Constructs a 2x2 contingency table:
          Method B Pass | Method B Fail
        Method A Pass:  a  |  b
        Method A Fail:  c  |  d
        
        Tests whether the marginal proportions differ (b != c).
        Uses exact binomial test when b+c < 25, chi-squared otherwise.
        """
        assert len(method_a_outcomes) == len(method_b_outcomes)
        # Build contingency table
        a = b = c = d = 0
        for ma, mb in zip(method_a_outcomes, method_b_outcomes):
            if ma and mb: a += 1
            elif ma and not mb: b += 1
            elif not ma and mb: c += 1
            else: d += 1
        
        n = b + c
        if n == 0:
            return {'statistic': 0, 'p_value': 1.0, 'significant': False, 'table': [a,b,c,d], 'contingency_table': {'a': a, 'b': b, 'c': c, 'd': d}}
        
        if n < 25:
            # Exact binomial test (support both modern and legacy scipy)
            if hasattr(scipy.stats, 'binomtest'):
                p_value = float(scipy.stats.binomtest(b, n, 0.5).pvalue)
            else:
                p_value = float(scipy.stats.binom_test(b, n, 0.5))
        else:
            # Chi-squared approximation
            statistic = (abs(b - c) - 1)**2 / (b + c)
            p_value = 1 - scipy.stats.chi2.cdf(statistic, df=1)
        
        return {
            'statistic': (b-c)**2 / max(n, 1),
            'p_value': p_value,
            'significant': p_value < 0.05,
            'contingency_table': {'a': a, 'b': b, 'c': c, 'd': d}
        }
    
    @staticmethod
    def bootstrap_ci(data: List[float], n_bootstrap: int = 10000, 
                     confidence: float = 0.95, statistic=np.mean) -> Dict:
        """Bootstrap confidence interval using percentile method."""
        if not data:
            return {'mean': 0.0, 'ci_lower': 0.0, 'ci_upper': 0.0, 'confidence': confidence, 'n_bootstrap': n_bootstrap}
        data = np.array(data)
        bootstrap_stats = []
        for _ in range(n_bootstrap):
            sample = np.random.choice(data, size=len(data), replace=True)
            bootstrap_stats.append(statistic(sample))
        
        alpha = 1 - confidence
        lower = float(np.percentile(bootstrap_stats, 100 * alpha / 2))
        upper = float(np.percentile(bootstrap_stats, 100 * (1 - alpha / 2)))
        
        return {
            'mean': float(statistic(data)),
            'ci_lower': lower,
            'ci_upper': upper,
            'confidence': confidence,
            'n_bootstrap': n_bootstrap
        }
    
    @staticmethod
    def cohens_h(p1: float, p2: float) -> float:
        """Cohen's h effect size for comparing two proportions."""
        return 2 * (np.arcsin(np.sqrt(p1)) - np.arcsin(np.sqrt(p2)))
    
    @staticmethod
    def cohens_d(group1: List[float], group2: List[float]) -> float:
        """Cohen's d effect size for two groups."""
        if not group1 or not group2:
            return 0.0
        n1, n2 = len(group1), len(group2)
        if n1 + n2 - 2 <= 0:
            return 0.0
        var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
        pooled_std = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))
        if pooled_std == 0:
            return 0.0
        return (np.mean(group1) - np.mean(group2)) / pooled_std
    
    @staticmethod
    def holm_bonferroni(p_values: List[float], alpha: float = 0.05) -> List[Dict]:
        """Holm-Bonferroni correction for multiple comparisons."""
        n = len(p_values)
        sorted_indices = np.argsort(p_values)
        results = [None] * n
        
        for rank, idx in enumerate(sorted_indices):
            adjusted_alpha = alpha / (n - rank)
            results[idx] = {
                'original_p': p_values[idx],
                'adjusted_alpha': adjusted_alpha,
                'significant': p_values[idx] < adjusted_alpha,
                'rank': rank + 1
            }
        return results
