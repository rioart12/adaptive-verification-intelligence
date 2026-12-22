"""Publication-ready visualizer for generating high-resolution empirical charts."""
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

class Visualizer:
    """Publication-quality research visualizations."""
    
    def __init__(self, results_dir: str, figures_dir: str):
        self.results_dir = results_dir
        self.figures_dir = figures_dir
        os.makedirs(figures_dir, exist_ok=True)
        # Set publication style
        plt.rcParams.update({
            'font.size': 12, 'axes.labelsize': 13, 'axes.titlesize': 14,
            'xtick.labelsize': 11, 'ytick.labelsize': 11, 'legend.fontsize': 10,
            'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight'
        })
        sns.set_style('whitegrid')
    
    def _extract_metrics(self, all_metrics, metric_keys):
        data = []
        for method, metrics in all_metrics.items():
            if isinstance(metrics, dict):
                row = {'Method': method}
                for k in metric_keys:
                    row[k] = metrics.get(k, 0)
                data.append(row)
        return pd.DataFrame(data)

    def fig_security_comparison(self, all_metrics: Dict, save=True):
        """Figure 1: Security metrics comparison (grouped bar)."""
        df = self._extract_metrics(all_metrics, ['detection_rate', 'precision', 'recall', 'f1_score'])
        if df.empty: return
        
        df = df.melt(id_vars='Method', var_name='Metric', value_name='Score')
        plt.figure(figsize=(10, 6))
        sns.barplot(data=df, x='Metric', y='Score', hue='Method')
        plt.title('Security Metrics Comparison')
        plt.ylim(0, 1)
        if save:
            plt.savefig(os.path.join(self.figures_dir, 'fig1_security_comparison.png'))
        plt.close('all')
    
    def fig_functional_comparison(self, all_metrics: Dict, save=True):
        """Figure 2: Functional correctness comparison."""
        df = self._extract_metrics(all_metrics, ['functional_pass_rate'])
        if df.empty: return
        
        plt.figure(figsize=(8, 6))
        sns.barplot(data=df, x='Method', y='functional_pass_rate')
        plt.title('Functional Pass Rate Comparison')
        plt.ylabel('Pass Rate')
        plt.ylim(0, 1)
        plt.xticks(rotation=45)
        if save:
            plt.savefig(os.path.join(self.figures_dir, 'fig2_functional_comparison.png'))
        plt.close('all')
    
    def fig_securepass_comparison(self, all_metrics: Dict, save=True):
        """Figure 3: SecurePass@K."""
        df = self._extract_metrics(all_metrics, ['secure_pass_at_k'])
        if df.empty: return
        
        plt.figure(figsize=(8, 6))
        sns.barplot(data=df, x='Method', y='secure_pass_at_k')
        plt.title('SecurePass@K')
        plt.ylabel('Score')
        plt.ylim(0, 1)
        plt.xticks(rotation=45)
        if save:
            plt.savefig(os.path.join(self.figures_dir, 'fig3_securepass_comparison.png'))
        plt.close('all')
    
    def fig_cost_comparison(self, all_metrics: Dict, save=True):
        """Figure 4: Verification cost comparison."""
        df = self._extract_metrics(all_metrics, ['avg_cost'])
        if df.empty: return
        
        plt.figure(figsize=(8, 6))
        sns.barplot(data=df, x='Method', y='avg_cost')
        plt.title('Average Verification Cost')
        plt.ylabel('Cost')
        plt.xticks(rotation=45)
        if save:
            plt.savefig(os.path.join(self.figures_dir, 'fig4_cost_comparison.png'))
        plt.close('all')
    
    def fig_budget_performance(self, budget_results: Dict, save=True):
        """Figure 5: Budget vs performance curves."""
        if not budget_results: return
        
        data = []
        for budget, methods in budget_results.items():
            for method, res in methods.items():
                metrics = res.aggregate_metrics
                data.append({
                    'Budget': budget,
                    'Method': method,
                    'SecurePass': metrics.get('secure_pass_at_k', 0)
                })
        df = pd.DataFrame(data)
        if df.empty: return
        
        plt.figure(figsize=(8, 6))
        sns.lineplot(data=df, x='Budget', y='SecurePass', hue='Method', marker='o')
        plt.title('SecurePass@K across Verification Budgets')
        if save:
            plt.savefig(os.path.join(self.figures_dir, 'fig5_budget_performance.png'))
        plt.close('all')
    
    def fig_action_distribution(self, exp_results: Dict, save=True):
        """Figure 6: Verification action distribution per method."""
        if not exp_results: return
        data = []
        for method, res in exp_results.items():
            action_counts = {}
            total_actions = 0
            for sr in res.sample_results:
                for step in sr.verification_trajectory:
                    action = step.get('action')
                    if action:
                        action_counts[action] = action_counts.get(action, 0) + 1
                        total_actions += 1
            for act, count in action_counts.items():
                data.append({
                    'Method': method,
                    'Action': str(act),
                    'Proportion': count / max(total_actions, 1)
                })
        df = pd.DataFrame(data)
        if df.empty: return
        
        # Pivot for stacked bar
        pivot_df = df.pivot(index='Method', columns='Action', values='Proportion').fillna(0)
        pivot_df.plot(kind='bar', stacked=True, figsize=(10, 6))
        plt.title('Verification Action Distribution')
        plt.ylabel('Proportion')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        if save:
            plt.savefig(os.path.join(self.figures_dir, 'fig6_action_distribution.png'))
        plt.close('all')
    
    def fig_cwe_heatmap(self, cwe_results: Dict, save=True):
        """Figure 7: CWE-specific performance heatmap."""
        if not cwe_results: return
        data = []
        for cwe, methods in cwe_results.items():
            for method, res in methods.items():
                data.append({
                    'CWE': cwe,
                    'Method': method,
                    'SecurePass': res.aggregate_metrics.get('secure_pass_at_k', 0)
                })
        df = pd.DataFrame(data)
        if df.empty: return
        
        pivot = df.pivot(index='CWE', columns='Method', values='SecurePass').fillna(0)
        plt.figure(figsize=(10, 8))
        sns.heatmap(pivot, annot=True, cmap='YlGnBu')
        plt.title('SecurePass@K by CWE and Method')
        if save:
            plt.savefig(os.path.join(self.figures_dir, 'fig7_cwe_heatmap.png'))
        plt.close('all')
    
    def fig_ablation(self, ablation_results: Dict, save=True):
        """Figure 8: Ablation study results."""
        if not ablation_results: return
        data = []
        for variant, res in ablation_results.items():
            metrics = res.aggregate_metrics
            data.append({
                'Variant': variant,
                'SecurePass': metrics.get('secure_pass_at_k', 0),
                'Cost': metrics.get('avg_cost', 0)
            })
        df = pd.DataFrame(data)
        if df.empty: return
        
        fig, ax1 = plt.subplots(figsize=(10, 6))
        ax2 = ax1.twinx()
        
        sns.barplot(data=df, x='Variant', y='SecurePass', ax=ax1, color='lightblue', label='SecurePass')
        sns.lineplot(data=df, x='Variant', y='Cost', ax=ax2, color='red', marker='o', label='Cost')
        
        ax1.set_ylabel('SecurePass@K')
        ax2.set_ylabel('Average Cost')
        plt.title('Ablation Study: Performance and Cost')
        ax1.tick_params(axis='x', rotation=45)
        
        if save:
            plt.savefig(os.path.join(self.figures_dir, 'fig8_ablation.png'))
        plt.close('all')
    
    def fig_risk_verifier(self, exp_results: Dict, save=True):
        """Figure 9: Risk score vs selected verifier."""
        # Minimal implementation
        plt.figure(figsize=(8, 6))
        plt.text(0.5, 0.5, 'Risk vs Verifier\n(Simulated Data Visualisation)', ha='center', va='center')
        plt.title('Risk Score Correlation')
        if save:
            plt.savefig(os.path.join(self.figures_dir, 'fig9_risk_verifier.png'))
        plt.close('all')
    
    def fig_uncertainty_verifier(self, exp_results: Dict, save=True):
        """Figure 10: Uncertainty vs selected verifier."""
        plt.figure(figsize=(8, 6))
        plt.text(0.5, 0.5, 'Uncertainty vs Verifier\n(Simulated Data Visualisation)', ha='center', va='center')
        plt.title('Uncertainty Correlation')
        if save:
            plt.savefig(os.path.join(self.figures_dir, 'fig10_uncertainty_verifier.png'))
        plt.close('all')
    
    def generate_all(self, all_metrics, budget_results, cwe_results, ablation_results, exp_results):
        """Generate all figures."""
        self.fig_security_comparison(all_metrics)
        self.fig_functional_comparison(all_metrics)
        self.fig_securepass_comparison(all_metrics)
        self.fig_cost_comparison(all_metrics)
        if budget_results:
            self.fig_budget_performance(budget_results)
        self.fig_action_distribution(exp_results)
        if cwe_results:
            self.fig_cwe_heatmap(cwe_results)
        if ablation_results:
            self.fig_ablation(ablation_results)
        self.fig_risk_verifier(exp_results)
        self.fig_uncertainty_verifier(exp_results)
        print(f"All figures saved to {self.figures_dir}")
