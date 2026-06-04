from typing import List
from pydantic import BaseModel, Field, field_validator
from steeljoint.geometry.kernel import Point2D, LocalCoordinateSystem

class Plate(BaseModel):
    id: str
    thickness: float = Field(..., description="Thickness of plate in mm")
    material_id: str = Field(..., description="Reference ID to steel material")
    vertices_2d: List[Point2D] = Field(..., description="Outer profile nodes in local 2D space")
    lcs: LocalCoordinateSystem = Field(default_factory=LocalCoordinateSystem)

    @field_validator("thickness")
    @classmethod
    def validate_thickness(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Plate thickness must be positive.")
        return v

    @field_validator("vertices_2d")
    @classmethod
    def validate_vertices(cls, v: List[Point2D]) -> List[Point2D]:
        if len(v) < 3:
            raise ValueError("Plate polygon must contain at least 3 vertices.")
        return v
