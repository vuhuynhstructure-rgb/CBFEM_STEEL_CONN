from enum import Enum
from typing import Dict, Optional
from pydantic import BaseModel, Field, field_validator

class SectionType(str, Enum):
    I_SECTION = "I"
    RHS = "RHS"
    CHS = "CHS"
    PLATE = "Plate"

class CrossSection(BaseModel):
    id: str
    name: str
    type: SectionType
    # Parameters dictionary: height (h), width (b), flange thickness (tf), web thickness (tw), radius (r), thickness (t)
    parameters: Dict[str, float] = Field(..., description="Dimensions in mm")

    @field_validator("parameters")
    @classmethod
    def validate_params(cls, v: Dict[str, float]) -> Dict[str, float]:
        for key, val in v.items():
            if val <= 0:
                raise ValueError(f"Section dimension parameter '{key}' must be positive.")
        return v
