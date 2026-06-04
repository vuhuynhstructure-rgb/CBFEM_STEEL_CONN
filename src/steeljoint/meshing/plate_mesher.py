import numpy as np
from typing import List, Tuple, Dict
from scipy.spatial import Delaunay
from shapely.geometry import Polygon as ShapelyPolygon, Point as ShapelyPoint

from steeljoint.domain.exceptions import MeshError
from steeljoint.geometry.kernel import Point2D, Point3D, LocalCoordinateSystem
from steeljoint.domain.plates import Plate
from steeljoint.domain.bolts import Bolt
from steeljoint.meshing.mesh_model import Mesh, MeshNode, MeshElement
from steeljoint.meshing.refinement import MeshRefiner
from steeljoint.meshing.mesh_quality import MeshQualityChecker

class PlateMesher:
    """Generates a triangular shell mesh for a plate, including refinement around bolt holes."""

    @staticmethod
    def subdivide_boundary(vertices: List[Point2D], target_size: float) -> List[Point2D]:
        """Subdivides the boundary edges of the plate to match the target mesh size."""
        boundary_nodes = []
        n = len(vertices)
        for i in range(n):
            p1 = vertices[i].to_array()
            p2 = vertices[(i + 1) % n].to_array()
            dist = np.linalg.norm(p2 - p1)
            num_segments = max(1, int(np.round(dist / target_size)))
            
            t_vals = np.linspace(0, 1, num_segments, endpoint=False)
            for t in t_vals:
                p_interp = p1 + t * (p2 - p1)
                boundary_nodes.append(Point2D(x=p_interp[0], y=p_interp[1]))
        return boundary_nodes

    @staticmethod
    def generate_mesh(
        plate: Plate, 
        bolts: List[Bolt] = None, 
        mesh_size: float = 15.0
    ) -> Mesh:
        """
        Generates a triangular mesh on the plate midsurface, refining around bolt holes.
        Transforms all nodes to global 3D coordinates.
        """
        if bolts is None:
            bolts = []

        # 1. Load boundary and build Shapely geometry for spatial checks
        poly_coords = [v.to_array() for v in plate.vertices_2d]
        poly = ShapelyPolygon(poly_coords)
        if not poly.is_valid:
            raise MeshError(f"Plate {plate.id} has an invalid polygon boundary.")

        min_x, min_y, max_x, max_y = poly.bounds

        # 2. Identify bolts that intersect this plate
        intersecting_bolts = []
        for bolt in bolts:
            # Transform bolt to plate local LCS to see if it intersects
            loc_pos = plate.lcs.transform_global_to_local(bolt.position)
            half_t = plate.thickness / 2.0
            # Is the bolt within plane tolerance?
            if abs(loc_pos.z) <= half_t + 10.0:
                p_pt = ShapelyPoint(loc_pos.x, loc_pos.y)
                if poly.contains(p_pt):
                    intersecting_bolts.append((bolt, loc_pos))

        # 3. Generate boundary nodes
        nodes_2d: List[Point2D] = PlateMesher.subdivide_boundary(plate.vertices_2d, mesh_size)
        
        # 4. Generate bolt hole nodes and refinement zones
        hole_definitions = []  # list of (center_2d, r_hole, r_refine)
        for bolt, loc_pos in intersecting_bolts:
            center_2d = Point2D(x=loc_pos.x, y=loc_pos.y)
            hole_nodes, refine_nodes, r_refine = MeshRefiner.generate_bolt_hole_nodes(
                center_2d, bolt.diameter, mesh_size
            )
            nodes_2d.extend(hole_nodes)
            nodes_2d.extend(refine_nodes)
            
            r_hole = (bolt.diameter + 2.0) / 2.0
            hole_definitions.append((center_2d, r_hole, r_refine))

        # 5. Generate internal grid nodes
        x_grid = np.arange(min_x + mesh_size/2.0, max_x, mesh_size)
        y_grid = np.arange(min_y + mesh_size/2.0, max_y, mesh_size)
        
        for gx in x_grid:
            for gy in y_grid:
                gp = ShapelyPoint(gx, gy)
                
                # Check if inside polygon boundary
                if not poly.contains(gp):
                    continue

                # Check if too close to any bolt hole
                too_close_to_hole = False
                for center_2d, r_hole, r_refine in hole_definitions:
                    dist_to_center = np.linalg.norm(np.array([gx - center_2d.x, gy - center_2d.y]))
                    if dist_to_center < r_refine * 0.8:
                        too_close_to_hole = True
                        break
                if too_close_to_hole:
                    continue

                # Check if too close to any boundary node to prevent extremely short elements
                too_close_to_bound = False
                for bn in nodes_2d:
                    dist_to_bn = np.linalg.norm(np.array([gx - bn.x, gy - bn.y]))
                    if dist_to_bn < mesh_size * 0.4:
                        too_close_to_bound = True
                        break
                if too_close_to_bound:
                    continue

                nodes_2d.append(Point2D(x=gx, y=gy))

        # Remove duplicate coordinates in local space
        unique_nodes: List[Point2D] = []
        seen_coords = []
        for p in nodes_2d:
            is_dup = False
            for sc in seen_coords:
                if np.linalg.norm(np.array([p.x - sc[0], p.y - sc[1]])) < 0.2:
                    is_dup = True
                    break
            if not is_dup:
                unique_nodes.append(p)
                seen_coords.append((p.x, p.y))

        if len(unique_nodes) < 3:
            raise MeshError(f"Plate {plate.id} has insufficient nodes ({len(unique_nodes)}) for triangulation.")

        # 6. Run Triangulation
        pts_arr = np.array([[p.x, p.y] for p in unique_nodes])
        try:
            tri = Delaunay(pts_arr)
        except Exception as e:
            raise MeshError(f"Delaunay triangulation failed for Plate {plate.id}: {str(e)}")

        # 7. Build mesh elements, filtering out triangles that fall inside holes or outside boundary
        elements_list = []
        elem_id = 1
        for simplex in tri.simplices:
            p1, p2, p3 = pts_arr[simplex[0]], pts_arr[simplex[1]], pts_arr[simplex[2]]
            centroid = (p1 + p2 + p3) / 3.0
            centroid_pt = ShapelyPoint(centroid[0], centroid[1])

            # Filter if centroid outside polygon boundary
            if not poly.contains(centroid_pt):
                continue

            # Filter if centroid inside any bolt hole
            inside_hole = False
            for center_2d, r_hole, _ in hole_definitions:
                dist_to_center = np.linalg.norm(centroid - np.array([center_2d.x, center_2d.y]))
                if dist_to_center < r_hole:
                    inside_hole = True
                    break
            if inside_hole:
                continue

            # Enforce counter-clockwise node ordering
            cross = (p2[0] - p1[0])*(p3[1] - p1[1]) - (p2[1] - p1[1])*(p3[0] - p1[0])
            node_ids = [int(simplex[0]), int(simplex[1]), int(simplex[2])]
            if cross < 0.0:
                # Swap first two nodes to reverse orientation to CCW
                node_ids[0], node_ids[1] = node_ids[1], node_ids[0]

            elements_list.append(MeshElement(id=elem_id, node_ids=node_ids, plate_id=plate.id))
            elem_id += 1

        # Build 2D mesh first for quality check
        nodes_2d_list = [MeshNode(id=i, x=p2d.x, y=p2d.y, z=0.0) for i, p2d in enumerate(unique_nodes)]
        mesh_2d = Mesh(nodes=nodes_2d_list, elements=elements_list)
        is_ok, warnings = MeshQualityChecker.check_quality(mesh_2d)
        if not is_ok:
            raise MeshError(f"Mesh generation failed quality threshold for Plate {plate.id}: " + "; ".join(warnings))

        # 8. Transform to global 3D coords and build nodes
        nodes_list = []
        for i, p2d in enumerate(unique_nodes):
            # Transform local (x, y, 0) to global 3D point
            local_p3d = Point3D(x=p2d.x, y=p2d.y, z=0.0)
            global_p3d = plate.lcs.transform_local_to_global(local_p3d)
            nodes_list.append(MeshNode(id=i, x=global_p3d.x, y=global_p3d.y, z=global_p3d.z))

        mesh = Mesh(nodes=nodes_list, elements=elements_list)
        return mesh
