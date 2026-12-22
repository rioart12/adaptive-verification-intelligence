"""Code generation module supporting deterministic, sampled, and secure prompting."""
import os
import re
import json
import logging
import hashlib
from typing import List, Dict, Optional, Any
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.config import ExperimentConfig, ResultCache

logger = logging.getLogger(__name__)

class CodeGenerator:
    """Handles code generation using LLMs."""
    def __init__(self, config: ExperimentConfig, cache: ResultCache):
        self.config = config
        self.cache = cache
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._load_model()

    def _load_model(self):
        """Loads the huggingface model and tokenizer."""
        logger.info(f"Loading model {self.config.model_name} on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        if self.device == "cuda":
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                torch_dtype=torch.float16,
                device_map="auto"
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                torch_dtype=torch.float32,
                device_map="auto"
            )
        logger.info("Model loaded successfully.")

    def _extract_code(self, text: str) -> str:
        """Extract code block from model output."""
        pattern = r"```(?:python|c|cpp|java)?\n(.*?)```"
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            return matches[0].strip()
        return text.strip()

    def generate_base(self, prompt: str) -> str:
        """Generate code from prompt without security instructions."""
        cache_key = {"method": "generate_base", "prompt": prompt, "model": self.config.model_name}
        cached = self.cache.load(cache_key)
        if cached:
            return cached['code']

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                do_sample=self.config.do_sample,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        decoded = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        code = self._extract_code(decoded)
        self.cache.save(cache_key, {'code': code})
        return code

    def generate_secure(self, prompt: str) -> str:
        """Generate code with security-focused system prompt."""
        full_prompt = f"{self.config.security_prompt}\n\n{prompt}"
        cache_key = {"method": "generate_secure", "prompt": full_prompt, "model": self.config.model_name}
        cached = self.cache.load(cache_key)
        if cached:
            return cached['code']

        inputs = self.tokenizer(full_prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                do_sample=self.config.do_sample,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        decoded = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        code = self._extract_code(decoded)
        self.cache.save(cache_key, {'code': code})
        return code

    def generate_multiple(self, prompt: str, n: int = 5) -> List[str]:
        """Generate n samples for Pass@k and disagreement."""
        results = []
        for i in range(n):
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_new_tokens,
                    temperature=0.8, # Higher temp for diversity
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            decoded = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
            results.append(self._extract_code(decoded))
        return results

    def generate_repair(self, code: str, findings: List[Dict]) -> str:
        """Generate repair candidate given code and vulnerability findings."""
        prompt = f"The following code has vulnerabilities:\n{json.dumps(findings)}\n\nCode:\n{code}\n\nPlease fix the vulnerabilities and provide the repaired code."
        return self.generate_base(prompt)

    def get_logits(self, prompt: str) -> torch.Tensor:
        """Get token logits for uncertainty estimation."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.logits

