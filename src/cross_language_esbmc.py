"""Cross-language verification preparation on C benchmarks (FormAI / Juliet) using native ESBMC."""
import os
import sys
sys.path.insert(0, os.path.abspath("."))
import shutil
import subprocess
import json
import logging
from typing import List, Dict, Any

from src.verifiers import ESBMCVerifier, VerificationAction, VerificationResult
from src.state import VerificationState
from src.policy import LinUCBPolicy, RiskBasedPolicy
from src.budget import BudgetManager
from src.dataset import JulietLoader, FormAILoader, CodeSample
from src.config import ExperimentConfig

logger = logging.getLogger(__name__)

def check_esbmc_environment() -> Dict[str, Any]:
    """Check if native ESBMC binary is installed and executable."""
    esbmc_path = shutil.which("esbmc")
    status = {
        "installed": esbmc_path is not None,
        "path": esbmc_path,
        "version": None
    }
    if esbmc_path:
        try:
            proc = subprocess.run(["esbmc", "--version"], capture_output=True, text=True, timeout=10)
            status["version"] = proc.stdout.strip() or proc.stderr.strip()
        except Exception as e:
            status["version"] = f"Error querying version: {e}"
    return status

def prepare_c_benchmark(dataset_name: str = "Juliet", num_samples: int = 50) -> List[CodeSample]:
    """Load or prepare C code benchmark samples for bounded model checking."""
    if dataset_name.lower() == "juliet":
        loader = JulietLoader()
        samples = loader.load(mode="full" if num_samples > 10 else "quick", quick_samples=num_samples)
        return samples
    elif dataset_name.lower() == "formai":
        loader = FormAILoader()
        samples = loader.load(mode="full" if num_samples > 10 else "quick", quick_samples=num_samples)
        return samples
    else:
        raise ValueError(f"Unknown C dataset: {dataset_name}")

def run_esbmc_verification(sample: CodeSample, timeout_sec: int = 60) -> VerificationResult:
    """Execute native ESBMC verification on a single C sample."""
    env = check_esbmc_environment()
    if not env["installed"]:
        return VerificationResult(
            verifier_name="ESBMC",
            status="UNKNOWN",
            security_findings=[],
            functional_result={},
            runtime=0.0,
            cost=5.0,
            evidence=["[UNAVAILABLE] Native ESBMC binary not found. Install via: sudo apt-get install esbmc or download from https://github.com/esbmc/esbmc/releases"],
            is_simulated=True
        )
        
    config = ExperimentConfig(enable_esbmc=True)
    verifier = ESBMCVerifier(config=config)
    
    # Write C code to temporary file
    temp_dir = "data/temp_c_eval"
    os.makedirs(temp_dir, exist_ok=True)
    filepath = os.path.join(temp_dir, f"{sample.id}.c")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(sample.reference_code or sample.prompt)
        
    res = verifier._verify_real(
        code=sample.reference_code or sample.prompt,
        language="c",
        cwe=sample.cwe,
        filepath=filepath
    )
    return res

if __name__ == "__main__":
    print("=== ESBMC CROSS-LANGUAGE VERIFICATION AUDIT ===")
    env = check_esbmc_environment()
    print(f"ESBMC Installed: {env['installed']}")
    print(f"Path: {env['path']}")
    print(f"Version: {env['version']}")
    
    print("\nPreparing Juliet C benchmark samples...")
    samples = prepare_c_benchmark("Juliet", num_samples=10)
    print(f"Prepared {len(samples)} C benchmark samples.")
    if samples:
        print(f"Sample 0 ID: {samples[0].id}, Language: {samples[0].language}, CWE: {samples[0].cwe}")
