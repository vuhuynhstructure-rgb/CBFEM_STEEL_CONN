from pydantic import BaseModel, Field, field_validator

class MaterialSteel(BaseModel):
    id: str
    name: str
    fy: float = Field(..., description="Yield strength in MPa")
    fu: float = Field(..., description="Ultimate strength in MPa")
    E: float = Field(210000.0, description="Elastic modulus in MPa")
    nu: float = Field(0.3, description="Poisson ratio")

    @field_validator("fy")
    @classmethod
    def validate_fy(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Yield strength (fy) must be positive.")
        return v

    @field_validator("fu")
    @classmethod
    def validate_fu(cls, v: float, info) -> float:
        if v <= 0:
            raise ValueError("Ultimate strength (fu) must be positive.")
        fy_val = info.data.get("fy")
        if fy_val is not None and v < fy_val:
            raise ValueError("Ultimate strength (fu) cannot be less than yield strength (fy).")
        return v

    @field_validator("E")
    @classmethod
    def validate_E(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Elastic modulus (E) must be positive.")
        return v

class BoltGrade(BaseModel):
    id: str
    name: str
    fyb: float = Field(..., description="Yield strength of bolt in MPa")
    fub: float = Field(..., description="Ultimate strength of bolt in MPa")

    @field_validator("fyb", "fub")
    @classmethod
    def validate_strength(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("Bolt strength must be positive.")
        return v
