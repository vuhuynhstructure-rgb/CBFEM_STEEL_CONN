from pydantic import BaseModel, Field

class NodalLoad(BaseModel):
    node_id: int
    fx: float = 0.0 # Force in X direction (N)
    fy: float = 0.0 # Force in Y direction (N)
    fz: float = 0.0 # Force in Z direction (N)
    mx: float = 0.0 # Bending moment about X axis (Nmm)
    my: float = 0.0 # Bending moment about Y axis (Nmm)
    mz: float = 0.0 # Bending moment about Z axis (Nmm)
