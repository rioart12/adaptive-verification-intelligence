"""Automated vulnerability repair pipeline with re-verification and loop prevention."""
import hashlib
import logging
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional

from src.verifiers import VerificationAction, VerificationResult, SecurityFinding, VerifierPortfolio
from src.generation import CodeGenerator

logger = logging.getLogger(__name__)

@dataclass
class RepairResult:
    """Data class storing the outcome of a code repair attempt."""
    original_code: str
    repaired_code: str
    repair_attempts: int
    verification_results: List[VerificationResult]
    success: bool
    code_versions: List[str]  # Track all versions for loop detection

class RepairPipeline:
    """Handles LLM-based iterative code repair utilizing verification findings."""
    def __init__(self, code_generator: CodeGenerator, verifier_portfolio: VerifierPortfolio,
                 max_iterations: int = 3):
        self.code_generator = code_generator
        self.verifier_portfolio = verifier_portfolio
        self.max_iterations = max_iterations
    
    def repair(self, code: str, findings: List[SecurityFinding], 
               detecting_verifier: VerificationAction, language: str, cwe: str) -> RepairResult:
        """Attempt to repair code based on verification findings."""
        import hashlib
        code_versions = [code]
        verification_results = []
        current_code = code
        
        for i in range(self.max_iterations):
            # Generate repair
            repaired = self.code_generator.generate_repair(current_code, 
                [asdict(f) for f in findings])
            
            # Loop detection
            code_hash = hashlib.md5(repaired.encode()).hexdigest()
            if any(hashlib.md5(v.encode()).hexdigest() == code_hash for v in code_versions):
                logger.warning(f'Repair loop detected at iteration {i+1}')
                break
            
            code_versions.append(repaired)
            
            # Re-verify
            result = self.verifier_portfolio.verify(detecting_verifier, repaired, language, cwe)
            verification_results.append(result)
            
            if result.status == 'PASS':
                return RepairResult(
                    original_code=code, repaired_code=repaired,
                    repair_attempts=i+1, verification_results=verification_results,
                    success=True, code_versions=code_versions
                )
            
            current_code = repaired
            findings = result.security_findings
        
        return RepairResult(
            original_code=code, repaired_code=current_code,
            repair_attempts=len(code_versions)-1, verification_results=verification_results,
            success=False, code_versions=code_versions
        )
