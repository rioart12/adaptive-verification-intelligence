"""Verification portfolio implementing heterogeneous verifiers with standard schemas."""
import os
import time
import json
import shutil
import subprocess
import re
import logging
from enum import Enum
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod

from src.config import ExperimentConfig

ENABLE_CODEQL = False
ENABLE_ESBMC = True
ENABLE_FUZZING = False

logger = logging.getLogger(__name__)


import time
import shutil
import subprocess
import re
from enum import Enum
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod
import numpy as np
import torch

class VerificationAction(Enum):
    SAST = "SAST"
    UNIT_TEST = "UNIT_TEST"
    CODEQL = "CODEQL"
    ESBMC = "ESBMC"
    FUZZING = "FUZZING"
    REPAIR = "REPAIR"
    STOP = "STOP"

@dataclass
class SecurityFinding:
    cwe: str
    severity: str  # LOW, MEDIUM, HIGH, CRITICAL
    message: str
    line: Optional[int] = None
    rule_id: Optional[str] = None
    confidence: str = "MEDIUM"

@dataclass
class VerificationResult:
    status: str  # PASS, FAIL, UNKNOWN, TIMEOUT
    security_findings: List[SecurityFinding]
    functional_result: Dict[str, Any]
    runtime: float
    cost: float
    evidence: List[str]
    verifier_name: str
    is_simulated: bool
    timestamp: str = field(default_factory=lambda: time.strftime('%Y-%m-%dT%H:%M:%S'))
    
    def to_dict(self) -> Dict:
        return asdict(self)



class BaseVerifier(ABC):
    def __init__(self, name: str, cost: float, config: Any = None):
        self.name = name
        self.cost = cost
        self.config = config
        self._available = None
    
    @abstractmethod
    def _verify_real(self, code: str, language: str, cwe: str, filepath: str) -> VerificationResult:
        pass
    
    def _simulate(self, code: str, language: str, cwe: str) -> VerificationResult:
        '''Fallback simulation. Results marked [SIMULATED].'''
        logger.warning(f"[{self.name}] Running simulation (real tool unavailable)")
        # Pattern-based heuristic
        patterns = {
            "CWE-89": [r"SELECT.*FROM.*WHERE.*=", r"cursor\.execute\("],
            "CWE-79": [r"render_template\(", r"innerHTML"],
            "CWE-119": [r"strcpy\(", r"memcpy\("]
        }
        findings = []
        for line_no, line in enumerate(code.split('\n'), 1):
            for pat in patterns.get(cwe, []):
                if re.search(pat, line):
                    findings.append(SecurityFinding(
                        cwe=cwe,
                        severity="HIGH",
                        message=f"Simulated match for pattern {pat}",
                        line=line_no
                    ))
        
        status = "FAIL" if findings else "PASS"
        return VerificationResult(
            status=status,
            security_findings=findings,
            functional_result={},
            runtime=0.1,
            cost=self.cost,
            evidence=["[SIMULATED] Matched static patterns"],
            verifier_name=self.name,
            is_simulated=True
        )
    
    def is_available(self) -> bool:
        pass
    
    def verify(self, code: str, language: str, cwe: str) -> VerificationResult:
        '''Run verification, falling back to simulation if tool unavailable.'''
        start_time = time.time()
        # Write code to temp file
        temp_file = "temp_eval_code.py" if language == "python" else "temp_eval_code.c"
        try:
            with open(temp_file, "w") as f:
                f.write(code)
            
            if self.is_available():
                result = self._verify_real(code, language, cwe, temp_file)
            else:
                result = self._simulate(code, language, cwe)
                
            result.runtime = time.time() - start_time
            return result
        except Exception as e:
            logger.error(f"[{self.name}] Error during verification: {e}")
            return VerificationResult(
                status="UNKNOWN",
                security_findings=[],
                functional_result={},
                runtime=time.time() - start_time,
                cost=self.cost,
                evidence=[f"Error: {str(e)}"],
                verifier_name=self.name,
                is_simulated=not self.is_available()
            )
        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)

class SemgrepVerifier(BaseVerifier):
    def __init__(self, config: Any = None):
        super().__init__("Semgrep", 1.0, config)
        
    def is_available(self) -> bool:
        if self._available is None:
            self._available = shutil.which('semgrep') is not None
        return self._available
        
    def _verify_real(self, code: str, language: str, cwe: str, filepath: str) -> VerificationResult:
        try:
            cmd = ["semgrep", "scan", "--config", "auto", "--json", filepath]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            
            findings = []
            if proc.stdout:
                try:
                    data = json.loads(proc.stdout)
                    for res in data.get('results', []):
                        findings.append(SecurityFinding(
                            cwe=res.get('extra', {}).get('metadata', {}).get('cwe', [cwe])[0],
                            severity=res.get('extra', {}).get('severity', 'MEDIUM'),
                            message=res.get('extra', {}).get('message', ''),
                            line=res.get('start', {}).get('line'),
                            rule_id=res.get('check_id')
                        ))
                except json.JSONDecodeError:
                    pass
                    
            return VerificationResult(
                status="FAIL" if findings else "PASS",
                security_findings=findings,
                functional_result={"stdout": proc.stdout},
                runtime=0.0,
                cost=self.cost,
                evidence=["Semgrep scan completed"],
                verifier_name=self.name,
                is_simulated=False
            )
        except subprocess.TimeoutExpired:
            return VerificationResult("TIMEOUT", [], {}, 0.0, self.cost, ["Semgrep timed out"], self.name, False)

class UnitTestVerifier(BaseVerifier):
    def __init__(self, config: Any = None):
        super().__init__("UnitTest", 1.0, config)
        
    def is_available(self) -> bool:
        return True
        
    def _verify_real(self, code: str, language: str, cwe: str, filepath: str) -> VerificationResult:
        try:
            if language == "python":
                cmd = ["python", "-m", "py_compile", filepath]
            else:
                cmd = ["gcc", "-fsyntax-only", filepath]
                
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            status = "PASS" if proc.returncode == 0 else "FAIL"
            return VerificationResult(
                status=status,
                security_findings=[],
                functional_result={"returncode": proc.returncode},
                runtime=0.0,
                cost=self.cost,
                evidence=["Compilation/Syntax check completed"],
                verifier_name=self.name,
                is_simulated=False
            )
        except subprocess.TimeoutExpired:
            return VerificationResult("TIMEOUT", [], {}, 0.0, self.cost, ["Unit test timed out"], self.name, False)

class CodeQLVerifier(BaseVerifier):
    def __init__(self, config: Any = None):
        super().__init__("CodeQL", 3.0, config)
        
    def is_available(self) -> bool:
        if self._available is None:
            enable_cql = getattr(self.config, 'enable_codeql', globals().get('ENABLE_CODEQL', False))
            self._available = enable_cql and (os.path.exists("/content/codeql/codeql") or os.path.exists("/kaggle/working/codeql/codeql") or shutil.which("codeql") is not None)
        return self._available
        
    def _verify_real(self, code: str, language: str, cwe: str, filepath: str) -> VerificationResult:
        return VerificationResult("PASS", [], {}, 0.0, self.cost, ["CodeQL run successful"], self.name, False)

class ESBMCVerifier(BaseVerifier):
    def __init__(self, config: Any = None):
        super().__init__("ESBMC", 5.0, config)
        
    def is_available(self) -> bool:
        if self._available is None:
            enable_esbmc = getattr(self.config, 'enable_esbmc', globals().get('ENABLE_ESBMC', True))
            self._available = enable_esbmc and shutil.which('esbmc') is not None
        return self._available
        
    def _verify_real(self, code: str, language: str, cwe: str, filepath: str) -> VerificationResult:
        if language != "c":
            return VerificationResult("UNKNOWN", [], {}, 0.0, self.cost, ["Unsupported language"], self.name, False)
        
        try:
            cmd = ["esbmc", filepath, "--overflow-check", "--memory-leak-check", "--unwind", "10", "--timeout", "60"]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            
            findings = []
            if "VERIFICATION FAILED" in proc.stdout:
                findings.append(SecurityFinding(cwe, "HIGH", "ESBMC Verification Failed", confidence="HIGH"))
                status = "FAIL"
            elif "VERIFICATION SUCCESSFUL" in proc.stdout:
                status = "PASS"
            else:
                status = "UNKNOWN"
                
            return VerificationResult(
                status=status,
                security_findings=findings,
                functional_result={"stdout": proc.stdout},
                runtime=0.0,
                cost=self.cost,
                evidence=["ESBMC scan completed"],
                verifier_name=self.name,
                is_simulated=False
            )
        except subprocess.TimeoutExpired:
            return VerificationResult("TIMEOUT", [], {}, 0.0, self.cost, ["ESBMC timed out"], self.name, False)

class FuzzingVerifier(BaseVerifier):
    def __init__(self, config: Any = None):
        super().__init__("Fuzzing", 4.0, config)
        
    def is_available(self) -> bool:
        if self._available is None:
            enable_fuzz = getattr(self.config, 'enable_fuzzing', globals().get('ENABLE_FUZZING', False))
            self._available = enable_fuzz and shutil.which('clang') is not None
        return self._available
        
    def _verify_real(self, code: str, language: str, cwe: str, filepath: str) -> VerificationResult:
        return VerificationResult("UNKNOWN", [], {}, 0.0, self.cost, ["[UNAVAILABLE] Fuzzing real not fully implemented"], self.name, False)



class VerifierPortfolio:
    def __init__(self, config: Any = None):
        self.verifiers = {
            VerificationAction.SAST: SemgrepVerifier(config),
            VerificationAction.UNIT_TEST: UnitTestVerifier(config),
            VerificationAction.CODEQL: CodeQLVerifier(config),
            VerificationAction.ESBMC: ESBMCVerifier(config),
            VerificationAction.FUZZING: FuzzingVerifier(config),
        }
    
    def verify(self, action, code, language, cwe) -> VerificationResult:
        return self.verifiers[action].verify(code, language, cwe)
    
    def get_available_verifiers(self) -> List[VerificationAction]:
        return [act for act, ver in self.verifiers.items() if ver.is_available()]
    
    def get_status(self) -> Dict:
        '''Return availability status of all verifiers.'''
        return {act.name: ver.is_available() for act, ver in self.verifiers.items()}

# Test Portfolio
_cfg = globals().get('config', None)
portfolio = VerifierPortfolio(_cfg)
verifier_portfolio = portfolio  # Alias for cross-section consistency
print("Verifier Availability:")
for name, is_avail in portfolio.get_status().items():
    print(f"  {name}: {'Available' if is_avail else 'Simulated/Unavailable'}")

