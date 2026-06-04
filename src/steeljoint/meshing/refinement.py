import numpy as np
from typing import List, Tuple
from steeljoint.geometry.kernel import Point2D

class MeshRefiner:
    """Generates denser nodal patterns around bolt holes and other regions of interest."""

    @staticmethod
    def generate_bolt_hole_nodes(
        center: Point2D, 
        bolt_diameter: float, 
        base_mesh_size: float
    ) -> Tuple[List[Point2D], List[Point2D], float]:
        """
        Generates nodes along the bolt hole edge and a concentric refinement boundary.
        Returns:
            hole_nodes: list of points directly on the hole perimeter (d_hole = d + 2mm)
            refine_nodes: list of points on a concentric circle of radius 1.5 * r_hole
            clearance_radius: radius below which no internal grid nodes should be generated
        """
        r_hole = (bolt_diameter + 2.0) / 2.0  # Standard clearance hole (d + 2mm)
        r_refine = 1.8 * r_hole

        # Determine number of subdivisions (minimum 8 for circular profile)
        num_pts = max(8, int(np.ceil(2 * np.pi * r_hole / (base_mesh_size / 2.0))))
        # Make it even
        if num_pts % 2 != 0:
            num_pts += 1

        angles = np.linspace(0, 2 * np.pi, num_pts, endpoint=False)

        hole_nodes = []
        refine_nodes = []

        for ang in angles:
            hx = center.x + r_hole * np.cos(ang)
            hy = center.y + r_hole * np.sin(ang)
            hole_nodes.append(Point2D(x=hx, y=hy))

            rx = center.x + r_refine * np.cos(ang)
            ry = center.y + r_refine * np.sin(ang)
            refine_nodes.append(Point2D(x=rx, y=ry))

        return hole_nodes, refine_nodes, r_refine
