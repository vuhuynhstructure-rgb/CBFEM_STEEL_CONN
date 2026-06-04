from typing import List
from pydantic import BaseModel, Field

class BoundaryCondition(BaseModel):
    node_id: int
    # Constraint flags for global DOFs [u_x, u_y, u_z, theta_x, theta_y, theta_z]. True = fixed, False = free.
    fixed_dofs: List[bool] = Field(default_factory=lambda: [True, True, True, True, True, True])
