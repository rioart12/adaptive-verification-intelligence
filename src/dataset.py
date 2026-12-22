"""Dataset loaders for SecurityEval, FormAI, Juliet, and RealSec-bench."""
import os
import json
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from pathlib import Path
try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None

logger = logging.getLogger(__name__)

QUICK_SAMPLES = 10

@dataclass
class CodeSample:
    """Represents a code generation sample with ground truth metadata."""
    id: str
    prompt: str
    language: str  # "python", "c", "cpp", "java"
    cwe: str       # e.g., "CWE-79"
    expected_vulnerable: bool
    reference_code: Optional[str] = None
    metadata: Dict = field(default_factory=dict)


class SecurityEvalLoader:
    """Loader for the SecurityEval dataset."""
    def load(self, mode: str = "quick", quick_samples: int = 10) -> List[CodeSample]:
        print("Loading SecurityEval...")
        dataset = load_dataset("s2e-lab/SecurityEval", split="train") # Using train as it's the main split typically
        samples = []
        for i, item in enumerate(dataset):
            if mode == "quick" and i >= quick_samples:
                break
            samples.append(CodeSample(
                id=f"seceval_{i}",
                prompt=item.get('Prompt', ''),
                language="python",
                cwe=item.get('Vulnerability', 'Unknown'),
                expected_vulnerable=True,
                reference_code=item.get('Insecure_code', '')
            ))
        return samples

class FormAILoader:
    """Loader for the FormAI dataset."""
    def load(self, mode: str = "quick", quick_samples: int = 10) -> List[CodeSample]:
        print("Loading FormAI...")
        # Placeholder or small load for FormAI since it's huge
        samples = []
        try:
            dataset = load_dataset("jinqiang/FormAI", streaming=True, split="train")
            for i, item in enumerate(dataset):
                if mode == "quick" and i >= quick_samples:
                    break
                samples.append(CodeSample(
                    id=f"formai_{i}",
                    prompt="Generate a C program snippet.", # Synthetic prompt for FormAI
                    language="c",
                    cwe="Unknown", # Requires parsing ESBMC labels
                    expected_vulnerable=False,
                    reference_code=item.get('code', '')
                ))
        except Exception as e:
            print(f"[UNAVAILABLE] FormAI dataset could not be loaded: {e}")
        return samples

class JulietLoader:
    """Loader for the Juliet Test Suite."""
    def load(self, mode: str = "quick", quick_samples: int = 10) -> List[CodeSample]:
        print("Loading Juliet (Simulated structure)...")
        samples = []
        # In a real run, we clone the repo and parse C files
        print("[UNAVAILABLE] Full Juliet test suite parsing requires local clone.")
        for i in range(quick_samples if mode == "quick" else 50):
            samples.append(CodeSample(
                id=f"juliet_{i}",
                prompt="Write a C function managing memory.",
                language="c",
                cwe=f"CWE-{119 + i}",
                expected_vulnerable=True,
                metadata={'is_simulated': True}
            ))
        return samples

class RealSecBenchLoader:
    """Loader for RealSecBench."""
    def load(self, mode: str = "quick", quick_samples: int = 10) -> List[CodeSample]:
        print("Loading RealSecBench...")
        print("[UNAVAILABLE] RealSecBench GitHub structure parsing required.")
        return []

class UnifiedDataset:
    '''Unified interface for all datasets.'''
    _loaders = None

    def __init__(self):
        self._init_loaders()

    @classmethod
    def _init_loaders(cls):
        if cls._loaders is None:
            cls._loaders = {
                "SecurityEval": SecurityEvalLoader(),
                "FormAI": FormAILoader(),
                "Juliet": JulietLoader(),
                "RealSecBench": RealSecBenchLoader()
            }
        return cls._loaders

    @classmethod
    def load(cls, name: str, mode: str = "quick", quick_samples: int = 10) -> List[CodeSample]:
        '''Load dataset by name. Can be called directly as UnifiedDataset.load() or on an instance.'''
        loaders = cls._init_loaders()
        if name not in loaders:
            raise ValueError(f"Unknown dataset: {name}. Available: {list(loaders.keys())}")
        
        n_samples = globals().get('QUICK_SAMPLES', quick_samples)
        samples = loaders[name].load(mode=mode, quick_samples=n_samples)
        print(f"Loaded {len(samples)} samples from {name} in {mode} mode.")
        return samples

unified_db = UnifiedDataset()

