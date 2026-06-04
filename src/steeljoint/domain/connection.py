from pydantic import BaseModel, Field
from steeljoint.geometry.kernel import LocalCoordinateSystem

class Member(BaseModel):
    id: str
    name: str
    cross_section_id: str = Field(..., description="Reference ID to CrossSection")
    material_id: str = Field(..., description="Reference ID to MaterialSteel")
    lcs: LocalCoordinateSystem = Field(default_factory=LocalCoordinateSystem)
    is_bearing: bool = Field(False, description="True if this is the support/restrained member")
