from typing import Optional, List, Dict
import numpy as np
from steeljoint.domain.project import ConnectionProject
from steeljoint.cbfem.model_builder import AnalysisModel
from steeljoint.domain.result import DesignSummary, ComponentCheckResult

class AppState:
    """Manages the in-memory state of the active steel connection project."""
    
    def __init__(self):
        self.project: Optional[ConnectionProject] = None
        self.filepath: Optional[str] = None
        
        # Solved analysis states
        self.model: Optional[AnalysisModel] = None
        self.displacements: Optional[np.ndarray] = None
        self.reactions: Optional[np.ndarray] = None
        self.stresses: Optional[Dict[int, np.ndarray]] = None # elem_id -> [sx, sy, txy, vm]
        self.summary: Optional[DesignSummary] = None
        
        self.is_dirty: bool = False
        self.diagnostics_messages: List[str] = []

    def set_project(self, project: ConnectionProject, filepath: Optional[str] = None) -> None:
        self.project = project
        self.filepath = filepath
        self.is_dirty = False
        
        # Reset solver states
        self.model = None
        self.displacements = None
        self.reactions = None
        self.stresses = None
        self.summary = None
        self.diagnostics_messages = []
