from enum import Enum
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class AnalysisStatus(str, Enum):
    SOLVED = "Solved"
    SINGULAR = "Singular Matrix"
    UNCONVERGED = "Unconverged"
    NOT_RUN = "Not Run"
    ERROR = "Error"

class CheckStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    WARNING = "WARNING"
    PRELIMINARY = "PRELIMINARY"
    NOT_IMPLEMENTED = "NOT_IMPLEMENTED"

class ComponentCheckResult(BaseModel):
    object_id: str
    check_name: str
    demand: float
    capacity: float
    utilization: float
    unit: str
    status: CheckStatus
    clause_ref: str
    formula_ref: str
    notes: str = ""

class SolverDiagnostics(BaseModel):
    status: AnalysisStatus
    message: str = ""
    residual_norm: float = 0.0
    max_displacement: float = 0.0
    unconstrained_dofs: List[int] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    convergence_history: List[Dict[str, Any]] = Field(default_factory=list)

class DesignSummary(BaseModel):
    overall_status: CheckStatus = CheckStatus.NOT_IMPLEMENTED
    governing_utilization: float = 0.0
    governing_check: str = ""
    component_results: List[ComponentCheckResult] = Field(default_factory=list)
    solver_diagnostics: Optional[SolverDiagnostics] = None
    provenance_id: str = ""
