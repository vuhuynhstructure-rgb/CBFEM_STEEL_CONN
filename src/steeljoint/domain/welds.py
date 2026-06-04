from typing import List
from pydantic import BaseModel, Field, field_validator
from steeljoint.geometry.kernel import Point3D

class WeldSegment(BaseModel):
    id: str
    start: Point3D = Field(..., description="Start point of weld line in 3D")
    end: Point3D = Field(..., description="End point of weld line in 3D")
    throat_thickness: float = Field(..., description="Fillet weld throat thickness in mm")
    connected_plates: List[str] = Field(..., description="IDs of plates joined by this weld segment")

    @field_validator("throat_thickness")
    @classmethod
    def validate_throat(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Weld throat thickness must be positive.")
        return v

    @field_validator("connected_plates")
    @classmethod
    def validate_plates(cls, v: List[str]) -> List[str]:
        if len(v) != 2:
            raise ValueError("Weld must connect exactly 2 plates.")
        return v
