"""Generators for all 9 research CSV tables and publication LaTeX summary."""
import os
import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

def generate_research_tables(all_metrics, exp_a_results, exp_b_results, exp_c_results, 
                              exp_e_results, stat_results, dataset, config):
    """Generate all CSV research tables."""
    results_dir = os.path.join(config.base_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    def save_csv(df, name):
        if not df.empty:
            df.to_csv(os.path.join(results_dir, f"{name}.csv"), index=False)
            
    # 1. main_results.csv
    main_data = []
    for m, metrics in all_metrics.items():
        if isinstance(metrics, dict):
            main_data.append({
                'Method': m,
                'Security F1': metrics.get('f1_score'),
                'Functional Pass': metrics.get('functional_pass_rate'),
                'SecurePass': metrics.get('secure_pass_at_k'),
                'Cost': metrics.get('avg_cost'),
                'Calls': metrics.get('avg_calls')
            })
    save_csv(pd.DataFrame(main_data), 'main_results')
    
    # 2. security_results.csv
    sec_data = []
    for m, metrics in all_metrics.items():
        if isinstance(metrics, dict):
            sec_data.append({
                'Method': m,
                'Detection Rate': metrics.get('detection_rate'),
                'Precision': metrics.get('precision'),
                'Recall': metrics.get('recall'),
                'F1': metrics.get('f1_score')
            })
    save_csv(pd.DataFrame(sec_data), 'security_results')
    
    # 3. functionality_results.csv
    save_csv(pd.DataFrame(main_data)[['Method', 'Functional Pass']], 'functionality_results')
    
    # 4. budget_results.csv
    if exp_b_results:
        b_data = []
        for b, methods in exp_b_results.items():
            for m, res in methods.items():
                b_data.append({
                    'Budget': b, 'Method': m,
                    'SecurePass': res.aggregate_metrics.get('secure_pass_at_k')
                })
        save_csv(pd.DataFrame(b_data), 'budget_results')
        
    # 5. cwe_results.csv
    if exp_c_results:
        c_data = []
        for cwe, methods in exp_c_results.items():
            for m, res in methods.items():
                c_data.append({
                    'CWE': cwe, 'Method': m,
                    'SecurePass': res.aggregate_metrics.get('secure_pass_at_k')
                })
        save_csv(pd.DataFrame(c_data), 'cwe_results')
        
    # 6. ablation_results.csv
    if exp_e_results:
        e_data = []
        for m, res in exp_e_results.items():
            e_data.append({
                'Variant': m,
                'SecurePass': res.aggregate_metrics.get('secure_pass_at_k'),
                'Cost': res.aggregate_metrics.get('avg_cost')
            })
        save_csv(pd.DataFrame(e_data), 'ablation_results')
        
    # 7. statistical_tests.csv
    if stat_results:
        save_csv(pd.DataFrame(stat_results), 'statistical_tests')
        
    # 8. policy_actions.csv & 9. error_analysis.csv are handled elsewhere or via ErrorAnalyzer.
    print(f"Generated research tables in {results_dir}")

generate_research_tables(all_metrics, exp_a_results, exp_b_results, exp_c_results,
                         exp_e_results, stat_results if 'stat_results' in dir() else [],
                         dataset, config)

def generate_latex_table(all_metrics):
    """Generate LaTeX table for paper inclusion."""
    lines = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"\centering")
    lines.append(r"\begin{tabular}{l c c c c c}")
    lines.append(r"\toprule")
    lines.append(r"Method & Sec F1 & Func Pass & SecurePass & Cost & Calls \\")
    lines.append(r"\midrule")
    for m, metrics in all_metrics.items():
        if isinstance(metrics, dict):
            sec = metrics.get('f1_score', 0)
            func = metrics.get('functional_pass_rate', 0)
            sp = metrics.get('secure_pass_at_k', 0)
            cost = metrics.get('avg_cost', 0)
            calls = metrics.get('avg_calls', 0)
            lines.append(f"{m} & {sec:.3f} & {func:.3f} & {sp:.3f} & {cost:.2f} & {calls:.2f} \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\caption{Main Results}")
    lines.append(r"\end{table}")
    return "\n".join(lines)

latex_table = generate_latex_table(all_metrics)
print("LaTeX Table Snippet:")
print(latex_table)
