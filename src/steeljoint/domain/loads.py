from typing import Dict, List
from pydantic import BaseModel, Field, field_validator

class MemberLoad(BaseModel):
    member_id: str
    N: float = Field(0.0, description="Axial force in N")
    Vy: float = Field(0.0, description="Shear force in Y in N")
    Vz: float = Field(0.0, description="Shear force in Z in N")
    Mx: float = Field(0.0, description="Torsional moment in Nmm")
    My: float = Field(0.0, description="Bending moment in Y in Nmm")
    Mz: float = Field(0.0, description="Bending moment in Z in Nmm")

class LoadCase(BaseModel):
    id: str
    name: str
    member_loads: List[MemberLoad] = Field(default_factory=list)

class LoadCombination(BaseModel):
    id: str
    name: str
    factors: Dict[str, float] = Field(..., description="Load case ID -> safety factor")

    @field_validator("factors")
    @classmethod
    def validate_factors(cls, v: Dict[str, float]) -> Dict[str, float]:
        if not v:
            raise ValueError("Load combination must contain at least one load case factor.")
        return v
