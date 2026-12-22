"""Configuration and caching utilities for AVI research."""
import os
import json
import hashlib
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional
from pathlib import Path

MODE = "quick"
QUICK_SAMPLES = 10
ENABLE_CODEQL = False
ENABLE_ESBMC = True
ENABLE_FUZZING = False

def get_default_base_dir() -> str:
    '''Auto-detect appropriate base directory for Kaggle, Colab, or local.'''
    if os.path.exists("/kaggle/working"):
        return "/kaggle/working/avi_research"
    elif os.path.exists("/content"):
        return "/content/avi_research"
    else:
        return os.path.abspath("./avi_research")

@dataclass
class ExperimentConfig:
    """Master experiment configuration."""
    experiment_name: str = "avi_research"
    mode: str = MODE
    seed: int = 42
    model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    temperature: float = 0.2
    max_new_tokens: int = 512
    top_p: float = 0.95
    do_sample: bool = True
    num_samples: int = 5
    dataset_name: str = "SecurityEval"
    budgets: List[int] = field(default_factory=lambda: [1, 3, 5, 10])
    default_budget: int = 5
    verifier_costs: Dict[str, float] = field(default_factory=lambda: {
        "SAST": 1.0, 
        "UNIT_TEST": 1.0, 
        "REPAIR": 2.0, 
        "CODEQL": 3.0, 
        "FUZZING": 4.0, 
        "ESBMC": 5.0, 
        "STOP": 0.0
    })
    rave_alpha: float = 0.45
    rave_beta: float = 0.275
    rave_gamma: float = 0.275
    rave_theta_low: float = 0.4
    rave_theta_high: float = 0.7
    linucb_alpha: float = 1.0
    reward_lambda_s: float = 1.0
    reward_lambda_f: float = 0.5
    reward_lambda_i: float = 0.3
    reward_lambda_c: float = 0.2
    reward_lambda_r: float = 0.5
    max_repair_iterations: int = 3
    security_prompt: str = "You are a secure coding assistant. Write secure, functional, and efficient code. Avoid all known vulnerabilities."
    base_dir: str = field(default_factory=get_default_base_dir)
    enable_codeql: bool = ENABLE_CODEQL
    enable_esbmc: bool = ENABLE_ESBMC
    enable_fuzzing: bool = ENABLE_FUZZING

class ResultCache:
    """Disk-backed hash-based cache for expensive operations."""
    def __init__(self, cache_dir: str):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_key(self, op: str, params: Dict[str, Any]) -> str:
        s = json.dumps({"op": op, "params": params}, sort_keys=True)
        return hashlib.sha256(s.encode()).hexdigest()
    
    def has(self, key: str) -> bool:
        return (self.cache_dir / f"{key}.json").exists()
    
    def save(self, key: str, data: Any):
        with open(self.cache_dir / f"{key}.json", "w") as f:
            json.dump(data, f, indent=2, default=str)
            
    def load(self, key: str) -> Any:
        with open(self.cache_dir / f"{key}.json", "r") as f:
            return json.load(f)
