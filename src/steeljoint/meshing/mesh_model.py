from typing import List, Dict, Any
import numpy as np
from pydantic import BaseModel, Field
from steeljoint.geometry.kernel import Point3D

class MeshNode(BaseModel):
    id: int
    x: float
    y: float
    z: float

    def to_point3d(self) -> Point3D:
        return Point3D(x=self.x, y=self.y, z=self.z)

    def to_array(self) -> np.ndarray:
        import numpy as np
        return np.array([self.x, self.y, self.z], dtype=float)

class MeshElement(BaseModel):
    id: int
    node_ids: List[int] = Field(..., description="IDs of nodes forming this element (e.g. 3 nodes for T3)")
    plate_id: str = Field(..., description="ID of parent Plate object")

class Mesh(BaseModel):
    nodes: List[MeshNode] = Field(default_factory=list)
    elements: List[MeshElement] = Field(default_factory=list)

    def get_node_by_id(self, node_id: int) -> MeshNode:
        for node in self.nodes:
            if node.id == node_id:
                return node
        raise KeyError(f"Node ID {node_id} not found in mesh.")
