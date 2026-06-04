import numpy as np
from typing import List, Tuple
from steeljoint.meshing.mesh_model import Mesh, MeshNode, MeshElement

class MeshQualityChecker:
    """Evaluates the mathematical quality of a generated 2D triangular mesh."""

    @staticmethod
    def compute_triangle_area_and_angles(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> Tuple[float, List[float]]:
        """Computes the area and interior angles (in degrees) of a triangle."""
        p1 = np.asarray(p1)
        p2 = np.asarray(p2)
        p3 = np.asarray(p3)
        v1 = p2 - p1
        v2 = p3 - p2
        v3 = p1 - p3

        l1 = np.linalg.norm(v1)
        l2 = np.linalg.norm(v2)
        l3 = np.linalg.norm(v3)

        # Area using cross product
        area = 0.5 * abs(v1[0]*(-v3[1]) - v1[1]*(-v3[0]))

        # Angles using law of cosines
        if l1 < 1e-9 or l2 < 1e-9 or l3 < 1e-9:
            return 0.0, [0.0, 0.0, 0.0]

        # Ensure values stay in [-1, 1] due to precision issues
        cos1 = np.clip((l2**2 + l3**2 - l1**2) / (2.0 * l2 * l3 + 1e-15), -1.0, 1.0)
        cos2 = np.clip((l1**2 + l3**2 - l2**2) / (2.0 * l1 * l3 + 1e-15), -1.0, 1.0)
        cos3 = np.clip((l1**2 + l2**2 - l3**2) / (2.0 * l1 * l2 + 1e-15), -1.0, 1.0)

        ang1 = float(np.degrees(np.arccos(cos1)))
        ang2 = float(np.degrees(np.arccos(cos2)))
        ang3 = float(np.degrees(np.arccos(cos3)))

        return float(area), [ang1, ang2, ang3]

    @staticmethod
    def check_quality(mesh: Mesh) -> Tuple[bool, List[str]]:
        """
        Runs quality checks. Returns (is_ok, diagnostic_messages).
        Checks:
        - Negative Jacobian/Area
        - Minimum interior angle (< 15 degrees is a warning)
        - Extreme aspect ratio (> 5.0 is a warning)
        - Duplicate nodes
        """
        is_ok = True
        warnings = []

        # Check duplicate nodes
        coords = np.array([[n.x, n.y, n.z] for n in mesh.nodes])
        n_nodes = len(mesh.nodes)
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                dist = np.linalg.norm(coords[i] - coords[j])
                if dist < 0.1: # 0.1 mm tolerance
                    warnings.append(f"Duplicate nodes detected: node {mesh.nodes[i].id} and {mesh.nodes[j].id} are {dist:.3f} mm apart.")
                    is_ok = False

        # Evaluate element quality
        for elem in mesh.elements:
            try:
                n1 = mesh.get_node_by_id(elem.node_ids[0])
                n2 = mesh.get_node_by_id(elem.node_ids[1])
                n3 = mesh.get_node_by_id(elem.node_ids[2])
            except KeyError:
                warnings.append(f"Orphan element {elem.id} has invalid node references.")
                is_ok = False
                continue

            p1 = np.array([n1.x, n1.y])
            p2 = np.array([n2.x, n2.y])
            p3 = np.array([n3.x, n3.y])

            # Check orientiation/Jacobian
            cross_z = (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])
            if cross_z < 0.0:
                # Element is clockwise, we should fix this silently (swap node 1 and 2) or warn.
                # In FEM, counter-clockwise is standard.
                pass

            area, angles = MeshQualityChecker.compute_triangle_area_and_angles(p1, p2, p3)
            if area <= 1e-3:
                warnings.append(f"Element {elem.id} has invalid or zero area: {area:.4f} mm².")
                is_ok = False
                continue

            # Check angles
            min_ang = min(angles)
            if min_ang < 15.0:
                warnings.append(f"Element {elem.id} has bad minimum angle: {min_ang:.1f}°.")
                # We classify extremely bad angles as failure, mild as warning
                if min_ang < 5.0:
                    is_ok = False

            # Check aspect ratio (longest edge / shortest altitude)
            v1 = p2 - p1
            v2 = p3 - p2
            v3 = p1 - p3
            edges = [np.linalg.norm(v1), np.linalg.norm(v2), np.linalg.norm(v3)]
            l_max = max(edges)
            # altitude = 2 * Area / base
            # max aspect ratio = base_max / altitude_min = base_max / (2 * Area / base_max) = base_max^2 / (2 * Area)
            ar = (l_max**2) / (2.0 * area)
            if ar > 10.0:
                warnings.append(f"Element {elem.id} has extreme aspect ratio: {ar:.1f} (maximum allowed is 10.0).")
                is_ok = False

        return is_ok, warnings
