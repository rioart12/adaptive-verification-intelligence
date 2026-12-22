"""Fine-grained error analysis categorized by CWE, verifier, risk level, uncertainty, and budget."""
import os
import pandas as pd
import logging
from typing import Dict, Any, List, Optional

from src.dataset import CodeSample
from src.pipeline import MethodResult

logger = logging.getLogger(__name__)

class ErrorAnalyzer:
    """Analyze failures and error patterns."""
    
    def analyze(self, exp_results: Dict[str, MethodResult], dataset: List[CodeSample]) -> pd.DataFrame:
        """Generate detailed error analysis."""
        errors = []
        for method_name, result in exp_results.items():
            if not result or not hasattr(result, 'sample_results'): continue
            for i, sr in enumerate(result.sample_results):
                sample = dataset[i] if i < len(dataset) else None
                if sr.final_security_status == 'VULNERABLE' or sr.final_functional_status == 'FAIL':
                    errors.append({
                        'sample_id': sr.sample_id,
                        'method': method_name,
                        'cwe': sample.cwe if sample else 'unknown',
                        'security_status': sr.final_security_status,
                        'functional_status': sr.final_functional_status,
                        'verifiers_used': [t.get('action') for t in sr.verification_trajectory if 'action' in t],
                        'total_cost': sr.total_cost,
                        'simulated': len(sr.simulated_verifiers_used) > 0,
                        'num_findings': sum(1 for t in sr.verification_trajectory 
                                          if 'result' in t and isinstance(t['result'], dict)
                                          and t['result'].get('security_findings')),
                    })
        
        df = pd.DataFrame(errors)
        
        if not df.empty:
            print("=== Error Analysis Summary ===")
            print(f"Total errors: {len(df)}")
            print(f"\nBy CWE:")
            print(df.groupby('cwe').size().sort_values(ascending=False).head(10))
            print(f"\nBy Method:")
            print(df.groupby('method').size())
            print(f"\nBy Security Status:")
            print(df.groupby('security_status').size())
        
        return df

error_analyzer = ErrorAnalyzer()
error_df = error_analyzer.analyze(exp_a_results, dataset)
if not error_df.empty:
    error_df.to_csv(os.path.join(config.base_dir, 'results', 'error_analysis.csv'), index=False)
