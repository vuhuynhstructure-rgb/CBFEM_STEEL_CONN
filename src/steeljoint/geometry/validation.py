from typing import List, Tuple
from shapely.geometry import Polygon as ShapelyPolygon, Point as ShapelyPoint
from steeljoint.domain.exceptions import GeometryError
from steeljoint.geometry.kernel import Point2D, Point3D, LocalCoordinateSystem
from steeljoint.domain.plates import Plate
from steeljoint.domain.bolts import Bolt

class GeometryValidator:
    """Provides methods for validating steel connection plate and bolt geometries."""
    
    @staticmethod
    def validate_plate_polygon(plate: Plate) -> None:
        """Checks if the plate polygon is closed, non-self-intersecting, and has positive area."""
        coords = [v.to_array() for v in plate.vertices_2d]
        
        # Check minimum edge length
        n = len(coords)
        for i in range(n):
            p1 = coords[i]
            p2 = coords[(i + 1) % n]
            dist = float(np_dist := np_norm(p1 - p2))
            if dist < 1.0: # 1 mm minimum edge length
                raise GeometryError(f"Plate {plate.id} has a micro-edge of length {dist:.3f} mm (minimum is 1.0 mm).")

        # Convert to Shapely polygon (Shapely automatically closes it if needed)
        try:
            poly = ShapelyPolygon(coords)
        except Exception as e:
            raise GeometryError(f"Plate {plate.id} geometry creation failed: {str(e)}")

        if not poly.is_valid:
            raise GeometryError(f"Plate {plate.id} has a self-intersecting or invalid polygon contour.")

        if poly.area <= 1e-3:
            raise GeometryError(f"Plate {plate.id} polygon has zero or negative area ({poly.area:.3f} mm²).")

    @staticmethod
    def check_bolt_position(bolt: Bolt, plate: Plate) -> Tuple[bool, str]:
        """
        Projects bolt 3D coordinate onto plate plane LCS and checks if it's inside the plate.
        Also checks edge distance (e_min = 1.2 * d).
        """
        # Transform bolt coordinates to plate local coordinate system
        loc_pos = plate.lcs.transform_global_to_local(bolt.position)
        
        # Check if bolt lies on the plate plane (Z coordinate close to zero, or within thickness / 2)
        half_t = plate.thickness / 2.0
        if abs(loc_pos.z) > half_t + 10.0:  # Allow 10mm tolerance for out-of-plane gap
            return False, f"Bolt {bolt.id} is too far out of plate {plate.id} plane (z = {loc_pos.z:.1f} mm)."

        # Represent as a 2D point
        p_2d = ShapelyPoint(loc_pos.x, loc_pos.y)
        coords = [v.to_array() for v in plate.vertices_2d]
        poly = ShapelyPolygon(coords)

        # Check if inside
        if not poly.contains(p_2d):
            return False, f"Bolt {bolt.id} center ({loc_pos.x:.1f}, {loc_pos.y:.1f}) is outside plate {plate.id} boundary."

        # Check edge distance
        edge_dist = poly.boundary.distance(p_2d)
        min_edge = 1.2 * bolt.diameter
        if edge_dist < min_edge:
            return False, (f"Bolt {bolt.id} is too close to plate {plate.id} edge: "
                            f"{edge_dist:.1f} mm measured, minimum is {min_edge:.1f} mm (1.2 * d).")

        return True, "Valid"

    @staticmethod
    def check_bolt_spacing(bolts: List[Bolt]) -> List[str]:
        """Checks if bolt spacing is sufficient (p_min = 2.2 * d)."""
        warnings = []
        n = len(bolts)
        for i in range(n):
            for j in range(i + 1, n):
                b1 = bolts[i]
                b2 = bolts[j]
                
                # Only check spacing if they share at least one connected plate
                shared = set(b1.connected_plates).intersection(b2.connected_plates)
                if not shared:
                    continue

                dist = b1.position.distance_to(b2.position)
                min_space = 2.2 * max(b1.diameter, b2.diameter)
                if dist < min_space:
                    warnings.append(
                        f"Bolts {b1.id} and {b2.id} are too close: spacing is {dist:.1f} mm, "
                        f"minimum is {min_space:.1f} mm (2.2 * d)."
                    )
        return warnings

def np_norm(v):
    import numpy as np
    return np.linalg.norm(v)
