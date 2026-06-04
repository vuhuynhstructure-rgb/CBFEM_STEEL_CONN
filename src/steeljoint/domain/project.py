from typing import List, Optional
from pydantic import BaseModel, Field, field_validator
from steeljoint.domain.materials import MaterialSteel, BoltGrade
from steeljoint.domain.sections import CrossSection
from steeljoint.domain.plates import Plate
from steeljoint.domain.bolts import Bolt
from steeljoint.domain.welds import WeldSegment
from steeljoint.domain.connection import Member
from steeljoint.domain.loads import LoadCase, LoadCombination

class ConnectionProject(BaseModel):
    id: str
    name: str
    materials: List[MaterialSteel] = Field(default_factory=list)
    bolt_grades: List[BoltGrade] = Field(default_factory=list)
    cross_sections: List[CrossSection] = Field(default_factory=list)
    plates: List[Plate] = Field(default_factory=list)
    bolts: List[Bolt] = Field(default_factory=list)
    welds: List[WeldSegment] = Field(default_factory=list)
    members: List[Member] = Field(default_factory=list)
    load_cases: List[LoadCase] = Field(default_factory=list)
    load_combinations: List[LoadCombination] = Field(default_factory=list)
    design_code: str = Field("EN1993-1-8", description="Design code standard to use")

    @field_validator("members")
    @classmethod
    def validate_bearing_member(cls, v: List[Member]) -> List[Member]:
        if not v:
            return v
        # Ensure at least one member is designated as bearing (if there are members at all)
        bearing_count = sum(1 for m in v if m.is_bearing)
        if bearing_count == 0:
            # Mark the first one as bearing automatically to avoid validation errors
            v[0].is_bearing = True
        return v
