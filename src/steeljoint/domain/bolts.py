from typing import List
from enum import Enum
from pydantic import BaseModel, Field, field_validator
from steeljoint.geometry.kernel import Point3D

class HoleType(str, Enum):
    STANDARD = "Standard"
    OVERSIZED = "Oversized"
    SLOTTED = "Slotted"

class Bolt(BaseModel):
    id: str
    diameter: float = Field(..., description="Nominal diameter of bolt in mm")
    grade_id: str = Field(..., description="Reference ID to BoltGrade")
    hole_type: HoleType = Field(HoleType.STANDARD)
    pretension_flag: bool = Field(False)
    position: Point3D = Field(..., description="3D coordinate position of bolt center")
    connected_plates: List[str] = Field(..., description="IDs of plates connected by this bolt")

    @field_validator("diameter")
    @classmethod
    def validate_diameter(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Bolt diameter must be positive.")
        return v

    @field_validator("connected_plates")
    @classmethod
    def validate_plates(cls, v: List[str]) -> List[str]:
        if len(v) < 2:
            raise ValueError("Bolt must connect at least 2 plates.")
        return v

class BoltGroup(BaseModel):
    id: str
    bolts: List[Bolt] = Field(default_factory=list)
