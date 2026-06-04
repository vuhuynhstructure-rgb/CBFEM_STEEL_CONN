from typing import List, Tuple
from pydantic import BaseModel, Field
import numpy as np
from steeljoint.domain.exceptions import GeometryError

class Point2D(BaseModel):
    x: float
    y: float

    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)

class Point3D(BaseModel):
    x: float
    y: float
    z: float

    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=float)

    def distance_to(self, other: 'Point3D') -> float:
        return float(np.linalg.norm(self.to_array() - other.to_array()))

class Vector3D(BaseModel):
    x: float
    y: float
    z: float

    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=float)

    def length(self) -> float:
        return float(np.linalg.norm(self.to_array()))

    def normalize(self) -> 'Vector3D':
        arr = self.to_array()
        norm = np.linalg.norm(arr)
        if norm < 1e-12:
            raise GeometryError("Cannot normalize a zero vector.")
        norm_arr = arr / norm
        return Vector3D(x=norm_arr[0], y=norm_arr[1], z=norm_arr[2])

    def dot(self, other: 'Vector3D') -> float:
        return float(np.dot(self.to_array(), other.to_array()))

    def cross(self, other: 'Vector3D') -> 'Vector3D':
        res = np.cross(self.to_array(), other.to_array())
        return Vector3D(x=res[0], y=res[1], z=res[2])

class LocalCoordinateSystem(BaseModel):
    """Local coordinate system defined by an origin and three orthogonal unit vectors."""
    origin: Point3D = Field(default_factory=lambda: Point3D(x=0, y=0, z=0))
    axis_x: Vector3D = Field(default_factory=lambda: Vector3D(x=1, y=0, z=0))
    axis_y: Vector3D = Field(default_factory=lambda: Vector3D(x=0, y=1, z=0))
    axis_z: Vector3D = Field(default_factory=lambda: Vector3D(x=0, y=0, z=1))

    model_config = {
        "arbitrary_types_allowed": True
    }

    def model_post_init(self, __context) -> None:
        # Validate orthogonality and normalization
        ux = self.axis_x.to_array()
        uy = self.axis_y.to_array()
        uz = self.axis_z.to_array()

        if not np.allclose(np.linalg.norm(ux), 1.0, atol=1e-5):
            raise GeometryError("Local X axis is not normalized.")
        if not np.allclose(np.linalg.norm(uy), 1.0, atol=1e-5):
            raise GeometryError("Local Y axis is not normalized.")
        if not np.allclose(np.linalg.norm(uz), 1.0, atol=1e-5):
            raise GeometryError("Local Z axis is not normalized.")

        if not np.allclose(np.dot(ux, uy), 0.0, atol=1e-5):
            raise GeometryError("Local X and Y axes are not orthogonal.")
        if not np.allclose(np.dot(ux, uz), 0.0, atol=1e-5):
            raise GeometryError("Local X and Z axes are not orthogonal.")
        if not np.allclose(np.dot(uy, uz), 0.0, atol=1e-5):
            raise GeometryError("Local Y and Z axes are not orthogonal.")

    def transform_local_to_global(self, local_point: Point3D) -> Point3D:
        """Transforms a point from LCS to global coordinate system."""
        p_loc = local_point.to_array()
        origin_arr = self.origin.to_array()
        ux = self.axis_x.to_array()
        uy = self.axis_y.to_array()
        uz = self.axis_z.to_array()
        # Rotation matrix R
        R = np.column_stack((ux, uy, uz))
        p_glob = origin_arr + R @ p_loc
        return Point3D(x=p_glob[0], y=p_glob[1], z=p_glob[2])

    def transform_global_to_local(self, global_point: Point3D) -> Point3D:
        """Transforms a point from global coordinate system to LCS."""
        p_glob = global_point.to_array()
        origin_arr = self.origin.to_array()
        ux = self.axis_x.to_array()
        uy = self.axis_y.to_array()
        uz = self.axis_z.to_array()
        R = np.column_stack((ux, uy, uz))
        p_loc = R.T @ (p_glob - origin_arr)
        return Point3D(x=p_loc[0], y=p_loc[1], z=p_loc[2])

class Plane(BaseModel):
    """Plane represented by a point on the plane and its normal vector."""
    point: Point3D
    normal: Vector3D

    def model_post_init(self, __context) -> None:
        self.normal = self.normal.normalize()

    def distance_to(self, point: Point3D) -> float:
        v = point.to_array() - self.point.to_array()
        return float(np.abs(np.dot(v, self.normal.to_array())))
