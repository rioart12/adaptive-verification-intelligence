# Adaptive Verification Intelligence for Secure Code Generation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

## 1. Executive Summary & Research Hypothesis

Recent breakthroughs in Large Language Models (LLMs) have substantially accelerated automated code synthesis. However, state-of-the-art models frequently synthesize functionally plausible code harboring severe security vulnerabilities (e.g., Common Weakness Enumeration, CWE Top 25). Existing automated defense mechanisms, such as uniform formal verification or static analysis pipelines, impose substantial computational overhead, state-space explosion, or high false-positive rates.

As established by **RAVE-Code** (*Alharby & Alssaiari, Computers, Materials & Continua, 2026*), static heuristic risk scoring ($RPS = \alpha\sigma + \beta\pi + \gamma\epsilon$) enables CWE-conditioned verification tiers via bounded model checking (ESBMC). However, RAVE-Code suffers from manually tuned heuristic weights, static routing boundaries, rigid tier mappings, and lack of dynamic adaptation under variable verification budgets.

This research artifact formulates program verification as a **Sequential Decision Process under Bounded Computational Budget**:

$$\max_{\pi} \mathbb{E}\left[\sum_{t=1}^T R_t(s_t, a_t) \;\Big|\; \sum_{t=1}^T c(a_t) \le B\right]$$

### Research Hypothesis
> *"Can an adaptive policy dynamically select heterogeneous verification actions under a fixed verification budget to improve the joint security and functional correctness of LLM-generated code compared with fixed and risk-based verification strategies?"*

---

## 2. System Architecture

```mermaid
flowchart TD
    NL["Natural Language Requirement"] --> LLM["Code LLM (Qwen2.5-Coder / CodeLlama)"]
    LLM --> CODE["Generated Code Snippet"]
    CODE --> R_U["Risk & Uncertainty Estimation"]
    R_U --> STATE["Verification State s_t (36-dim Context)"]
    STATE --> POL["Adaptive Verification Policy (LinUCB Contextual Bandit)"]
    POL --> ACT{"Action Selection a_t (Budget Masked)"}
    ACT -->|SAST| SAST["Semgrep Static Analysis"]
    ACT -->|UNIT_TEST| UT["pytest / gcc Syntax & Unit Test"]
    ACT -->|CODEQL| CQL["CodeQL Deep Taint Analysis"]
    ACT -->|ESBMC| ESBMC["ESBMC Bounded Model Checking"]
    ACT -->|FUZZING| FUZZ["libFuzzer Guided Fuzzing"]
    ACT -->|REPAIR| REP["LLM Guided Vulnerability Repair"]
    ACT -->|STOP| STOP["Final Acceptance"]
    SAST & UT & CQL & ESBMC & FUZZ --> OBS["Observe Result & Compute Reward R_t"]
    OBS --> UPD["Update State s_{t+1} & Bandit Weights"]
    UPD --> ACT
    REP --> CODE
```

---

## 3. Action Space & Standardized Output Schema

Each verifier operates under a strict budget cost model and returns a standardized `VerificationResult` schema:

```json
{
  "status": "PASS | FAIL | UNKNOWN | TIMEOUT",
  "security_findings": [
    {
      "cwe": "CWE-79",
      "severity": "HIGH",
      "message": "Potential cross-site scripting via unescaped output",
      "line": 14,
      "rule_id": "python.django.security.injection",
      "confidence": "HIGH"
    }
  ],
  "functional_result": {
    "returncode": 0,
    "stdout": "..."
  },
  "runtime": 0.42,
  "cost": 1.0,
  "evidence": ["Semgrep rule python.django.security.injection matched line 14"],
  "verifier_name": "Semgrep",
  "is_simulated": false,
  "timestamp": "2026-09-20T16:00:00"
}
```

### Verification Portfolio & Cost Model

| Action | Tool / Mechanism | Language Scope | Cost Units | Verification Strength |
| :--- | :--- | :--- | :--- | :--- |
| `SAST` | Semgrep Security Audit | Python, C/C++, Java | 1.0 | Fast pattern-based static audit |
| `UNIT_TEST` | `py_compile` / `pytest` / `gcc` | Polyglot | 1.0 | Functional correctness verification |
| `REPAIR` | LLM-driven targeted repair | Polyglot | 2.0 | Re-prompts model with verifier feedback |
| `CODEQL` | CodeQL CLI Bundle | Python, C/C++, Java | 3.0 | Inter-procedural dataflow & taint analysis |
| `FUZZING` | libFuzzer / AddressSanitizer | C/C++ | 4.0 | Guided mutation dynamic analysis |
| `ESBMC` | ESBMC SMT-based BMC | C/C++ | 5.0 | Bounded formal verification & counterexamples |
| `STOP` | Terminate decision sequence | Any | 0.0 | Commits final accepted code |

---

## 4. State Representation ($s_t \in \mathbb{R}^{36}$)

The MDP state context $s_t$ encapsulates 36 normalized signals:
1. **Risk Signal** ($\mathbb{R}^1$): Composite risk estimate from RAVE baseline or online-trained SGD classifier.
2. **Uncertainty Signal** ($\mathbb{R}^1$): Multi-source uncertainty (token entropy, sampling disagreement, verifier discordance).
3. **Complexity & Size** ($\mathbb{R}^2$): Normalized cyclomatic complexity and source line count.
4. **CWE Encoding** ($\mathbb{R}^8$): Locality-sensitive hash representation of the target weakness category.
5. **Functional & Security Indicators** ($\mathbb{R}^4$): Compilation status, test pass ratio, total finding count, critical finding count.
6. **Verifier Execution History** ($\mathbb{R}^5$): Binary vector denoting executed verifiers.
7. **Historical Verification Outcomes** ($\mathbb{R}^5$): Categorical encodings of previous verifier evaluations.
8. **Budget Features** ($\mathbb{R}^3$): Normalized remaining budget, lowest affordable cost, cumulative repair iteration count.
9. **Prior Action Encoding** ($\mathbb{R}^7$): One-hot vector representing previous action $a_{t-1}$.

---

## 5. Baselines Evaluated

The framework strictly benchmarks the proposed adaptive model against 7 established and competitive baselines:

* **B0 (Base LLM)**: Raw zero-shot code generation without post-generation verification.
* **B1 (Security Prompting)**: Standard security persona system prompt prefix without active verification.
* **B2 (Fixed Pipeline)**: Fixed uniform sequential execution (`SAST` $\to$ `UNIT_TEST` $\to$ `STOP`).
* **B3 (RAVE-Code Baseline)**: Reimplementation of Alharby & Alssaiari (2026) composite risk priority scoring:
  $$RPS = 0.45\sigma + 0.275\pi + 0.275\epsilon$$
  with three decision tiers ($\theta_L = 0.4, \theta_H = 0.7$) routing to Bandit SAST, standard ESBMC, or deep CWE-conditioned BMC.
* **B4 (Random Action Selection)**: Uniform random choice among affordable verifier actions.
* **B5 (Risk-Based Policy)**: Deterministic routing mapped purely to static vulnerability risk severity thresholds.
* **B6 (Uncertainty-Based Policy)**: Selective routing driven purely by epistemic uncertainty signals.
* **OURS (Adaptive Verification Intelligence)**: Disjoint LinUCB contextual bandit dynamically balancing exploration and exploitation under budget constraints.

---

## 6. Experimental Protocols

1. **Experiment A (Comparative Analysis)**: All 8 methods evaluated across the identical dataset samples, prompts, base LLM backbone, and default budget ($B=5$).
2. **Experiment B (Budget Sweeps)**: Scalability and efficiency curves across $B \in \{1, 3, 5, 10\}$.
3. **Experiment C (Cross-CWE Robustness)**: Granular performance stratification across distinct weakness classes (e.g., CWE-79, CWE-89, CWE-119, CWE-476).
4. **Experiment D (Cross-Language Evaluation)**: Comparative evaluation between Python (SecurityEval) and C (FormAI).
5. **Experiment E (Ablation Suite)**:
   - OURS Full
   - OURS $-$ Risk Signal
   - OURS $-$ Uncertainty Signal
   - OURS $-$ Cost Penalty ($\lambda_c = 0$)
   - OURS $-$ Dynamic Selection (Fixed Order under Budget)
   - OURS $-$ Functional Objective ($\lambda_f = 0$)
   - OURS $-$ Verification History

---

## 7. Statistical Testing & Metrics

* **Paired Binary Testing**: **McNemar's test** with continuity correction (and exact binomial formulation for discordant pairs $b+c < 25$) is deployed to evaluate paired security and functional outcomes across identical sample prompts.
* **Multiple Testing Correction**: **Holm-Bonferroni step-down procedure** controls the family-wise error rate (FWER) across all pairwise baseline comparisons at $\alpha = 0.05$.
* **Confidence Intervals**: 10,000-sample **percentile bootstrap confidence intervals** computed for all continuous metrics.
* **Effect Sizes**: **Cohen's $h$** for difference between proportions and **Cohen's $d$** for continuous distributions.
* **Core Metrics**:
  - Security: Detection Rate, Precision, Recall, $F_1$, Vulnerability Rate, CWE Coverage
  - Functional: Compilation Rate, Pass@1, Codex unbiased Pass@$k$
  - Joint: $\text{SecurePass@K} = P(\text{compiles} \land \text{passes\_tests} \land \text{no\_vulnerabilities})$
  - Efficiency: Total Verifier Calls, Cost per Sample, Token Overhead, Latency, Budget Utilization

---

## 8. Directory Structure

```
.
├── adaptive_verification_intelligence.ipynb   # Complete, standalone research Colab notebook
├── configs/
│   └── experiment_config.json                 # Serialized experiment configuration
├── data/                                      # Downloaded and cached datasets
├── src/                                       # Modular Python source library
│   ├── __init__.py
│   ├── config.py                              # Configuration dataclasses & cache
│   ├── dataset.py                             # SecurityEval, FormAI, Juliet loaders
│   ├── generation.py                          # LLM code generation & repair prompts
│   ├── verifiers.py                           # Semgrep, Unit test, CodeQL, ESBMC, Fuzzing
│   ├── risk.py                                # RAVE baseline & adaptive SGD risk
│   ├── uncertainty.py                         # Entropy, sampling & verifier disagreement
│   ├── state.py                               # 36-dim state representation & normalization
│   ├── policy.py                              # LinUCB bandit & baseline policies
│   ├── budget.py                              # BudgetManager & utilization tracking
│   ├── reward.py                              # Multi-objective reward calculation
│   ├── repair.py                              # Iterative vulnerability repair pipeline
│   ├── pipeline.py                            # VerificationPipeline & ExperimentRunner
│   ├── metrics.py                             # Security, functional, joint & policy metrics
│   ├── statistics.py                          # McNemar, Bootstrap CI, Cohen's h/d
│   ├── visualization.py                       # 10 publication-ready PNG figures (300 DPI)
│   ├── tables.py                              # 9 CSV research tables & LaTeX generators
│   └── error_analysis.py                      # Granular failure mode & error categorization
├── results/                                   # Generated CSV tables and metric logs
├── figures/                                   # 10 high-resolution publication figures
└── logs/                                      # Execution logs, reward logs, trajectory logs
```

---

## 9. How to Run

### Mode A: Kaggle Environment (Zero-Config, Highly Recommended)
1. Navigate to [Kaggle](https://www.kaggle.com/) $\to$ **New Notebook**.
2. Click **File $\to$ Import Notebook** and upload `adaptive_verification_intelligence.ipynb`.
3. In the right-hand **Settings** sidebar:
   - **Accelerator**: Select **GPU T4 x2** or **GPU P100**.
   - **Internet**: Toggle **Internet On** (required for model downloading & Semgrep rules).
4. Run the notebook:
   - In `MODE = "quick"`: Completes initial validation run in ~5–8 minutes.
   - In `MODE = "full"`: Executes the complete Scopus-ready experiment suite.
5. In Kaggle, all output CSV tables, 300 DPI figures, and `avi_research_results.zip` are saved automatically to `/kaggle/working/avi_research`. They will appear directly under the **Output** tab in the right panel for instant viewing and downloading.
6. **Zero Missing Dependencies**: The `UncertaintyEstimator` uses standard-library `difflib.SequenceMatcher` with automatic `Levenshtein` acceleration if present, preventing any `ModuleNotFoundError: No module named 'Levenshtein'` errors.

### Mode B: Google Colab
1. Open [Google Colab](https://colab.research.google.com/).
2. Select **File $\to$ Upload Notebook** and upload `adaptive_verification_intelligence.ipynb`.
3. Under **Runtime $\to$ Change runtime type**, select **T4 GPU** (available on free tier).
4. For pipeline verification, ensure `MODE = "quick"`.
5. Run all cells (`Ctrl + F9`). All generated CSV tables, figures, and serialized configs will be packaged into `avi_research_results.zip` and downloaded automatically.

### Mode B: Local Execution
```bash
# Clone the repository and navigate into the workspace
git clone <repo-url>
cd "Project parte 3"

# Install required research dependencies
pip install -r - <<EOF
transformers torch accelerate bitsandbytes datasets
semgrep tqdm scipy scikit-learn seaborn matplotlib radon huggingface_hub
EOF

# Execute experiments via modular python
python -c "
import src
from src.config import ExperimentConfig
from src.dataset import UnifiedDataset
config = ExperimentConfig(mode='quick')
print('AVI Framework initialized successfully under mode:', config.mode)
"
```

---

## 10. Research Integrity & Methodological Transparency

1. **No Simulated Fallbacks in Research Tables**: Results produced by fallback heuristic simulations are strictly tagged with `is_simulated = True`. Any sample result generated under simulation is flagged with warning banners and clearly partitioned from formal empirical claims.
2. **Reimplementation Transparency**: The RAVE-Code baseline is explicitly marked `[REIMPLEMENTED]` according to the published specification in Alharby & Alssaiari (2026).
3. **Deterministic Seeds**: All generation runs, sampling sequences, and bootstrap resampling passes are pegged to a fixed seed (`42`).
4. **Zero Hardcoded Benchmarks**: All tabular entries, figure coordinates, and confidence intervals are computed dynamically from observed execution traces.
