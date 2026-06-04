import numpy as np
from typing import List, Dict, Tuple, Any
from steeljoint.domain.exceptions import SolverError, GeometryError
from steeljoint.domain.project import ConnectionProject
from steeljoint.domain.plates import Plate
from steeljoint.domain.bolts import Bolt
from steeljoint.domain.welds import WeldSegment
from steeljoint.geometry.kernel import Point3D, Point2D
from steeljoint.meshing.mesh_model import Mesh, MeshNode, MeshElement
from steeljoint.meshing.plate_mesher import PlateMesher
from steeljoint.fem.elements import FlatShellTriangle3D
from steeljoint.fem.spring import SpringElement3D
from steeljoint.fem.boundary_conditions import BoundaryCondition
from steeljoint.fem.loads import NodalLoad
from steeljoint.cbfem.component_bolt import BoltComponent
from steeljoint.cbfem.component_weld import WeldComponent
from steeljoint.cbfem.component_contact import ContactComponent


class AnalysisModel:
    """Contains the assembled global finite element system and trace mappings."""
    def __init__(self):
        self.nodes: List[MeshNode] = []
        self.elements: List[FlatShellTriangle3D] = []
        self.springs: List[SpringElement3D] = []

        self.loads: List[NodalLoad] = []
        self.boundary_conditions: List[BoundaryCondition] = []
        
        # Mapping dictionaries for traceability
        self.bolt_spring_map: Dict[str, List[int]] = {}  # bolt_id -> list of spring element IDs
        self.weld_spring_map: Dict[str, List[int]] = {}  # weld_id -> list of spring element IDs
        self.plate_element_map: Dict[str, List[int]] = {} # plate_id -> list of CST element IDs
        self.node_plate_map: Dict[int, str] = {}         # global_node_id -> plate_id

    def get_node_by_id(self, node_id: int) -> MeshNode:
        for node in self.nodes:
            if node.id == node_id:
                return node
        raise KeyError(f"Node ID {node_id} not found in analysis model.")

class CBFEMBuilder:
    """Assembles a ConnectionProject into an AnalysisModel."""

    @staticmethod
    def build_analysis_model(project: ConnectionProject, mesh_size: float = 20.0, hardening_h: float = 1000.0) -> AnalysisModel:
        model = AnalysisModel()
        
        # 1. Mesh all plates and map their nodes globally
        global_node_counter = 0
        global_element_counter = 0
        global_spring_counter = 0

        # Mapping: plate_id -> {local_node_id: global_node_id}
        plate_node_mapping: Dict[str, Dict[int, int]] = {}

        # Dictionary of materials for fast lookups
        materials_dict = {mat.id: mat for mat in project.materials}
        bolt_grades_dict = {bg.id: bg for bg in project.bolt_grades}

        for plate in project.plates:
            # Generate mesh
            mesh = PlateMesher.generate_mesh(plate, project.bolts, mesh_size)
            
            # Map nodes to global space
            local_to_global = {}
            for node in mesh.nodes:
                g_id = global_node_counter
                model.nodes.append(MeshNode(id=g_id, x=node.x, y=node.y, z=node.z))
                model.node_plate_map[g_id] = plate.id
                local_to_global[node.id] = g_id
                global_node_counter += 1
            plate_node_mapping[plate.id] = local_to_global

            # Map elements to global space
            plate_elements_ids = []
            mat = materials_dict.get(plate.material_id)
            if mat is None:
                raise SolverError(f"Material {plate.material_id} for plate {plate.id} is missing.")

            for elem in mesh.elements:
                g_elem_id = global_element_counter
                g_node_ids = [local_to_global[nid] for nid in elem.node_ids]
                node_coords = [model.nodes[gnid].to_array() for gnid in g_node_ids]

                shell_elem = FlatShellTriangle3D(
                    id=g_elem_id,
                    node_ids=g_node_ids,
                    node_coords=node_coords,
                    thickness=plate.thickness,
                    E=mat.E,
                    nu=mat.nu,
                    lcs=plate.lcs,
                    fy=mat.fy,
                    H=hardening_h
                )
                model.elements.append(shell_elem)
                plate_elements_ids.append(g_elem_id)
                global_element_counter += 1

            model.plate_element_map[plate.id] = plate_elements_ids

        # 2. Connect Plates with Bolt Springs
        for bolt in project.bolts:
            if len(bolt.connected_plates) < 2:
                continue

            # Find matching nodes on the perimeter of the bolt hole in each plate
            # Project bolt to each plate local space and identify nodes
            plate_hole_nodes: Dict[str, List[int]] = {}  # plate_id -> list of global node IDs
            
            for plate_id in bolt.connected_plates:
                if plate_id not in plate_node_mapping:
                    continue
                
                plate = next(p for p in project.plates if p.id == plate_id)
                loc_pos = plate.lcs.transform_global_to_local(bolt.position)
                r_hole = (bolt.diameter + 2.0) / 2.0

                # Search nodes belonging to this plate that lie on the hole circumference
                matching_nodes = []
                g_nodes_map = plate_node_mapping[plate.id]
                for local_nid, global_nid in g_nodes_map.items():
                    g_node = model.nodes[global_nid]
                    # Transform node to plate local LCS to measure distance to bolt local center
                    n_loc = plate.lcs.transform_global_to_local(g_node.to_point3d())
                    dist = np.linalg.norm(np.array([n_loc.x - loc_pos.x, n_loc.y - loc_pos.y]))
                    
                    # Hole nodes are located on the perimeter: dist ≈ r_hole
                    if abs(dist - r_hole) < 1.5:  # 1.5 mm tolerance
                        matching_nodes.append(global_nid)

                if matching_nodes:
                    # Sort matching nodes by angle around the bolt center to align them across plates
                    angles = []
                    for gnid in matching_nodes:
                        g_node = model.nodes[gnid]
                        n_loc = plate.lcs.transform_global_to_local(g_node.to_point3d())
                        ang = np.arctan2(n_loc.y - loc_pos.y, n_loc.x - loc_pos.x)
                        angles.append((ang, gnid))
                    angles.sort()
                    plate_hole_nodes[plate_id] = [gnid for _, gnid in angles]

            # Connect the hole nodes of Plate A and Plate B using springs
            # For simplicity, we connect pairs of corresponding nodes on the first two plates
            p_ids = list(plate_hole_nodes.keys())
            if len(p_ids) >= 2:
                p_a, p_b = p_ids[0], p_ids[1]
                nodes_a = plate_hole_nodes[p_a]
                nodes_b = plate_hole_nodes[p_b]
                num_springs = min(len(nodes_a), len(nodes_b))

                if num_springs > 0:
                    bg = bolt_grades_dict.get(bolt.grade_id)
                    if bg is None:
                        raise SolverError(f"Bolt grade {bolt.grade_id} for bolt {bolt.id} is missing.")

                    # Grip length is the sum of thicknesses of connected plates
                    plate_a_obj = next(p for p in project.plates if p.id == p_a)
                    plate_b_obj = next(p for p in project.plates if p.id == p_b)
                    grip_length = plate_a_obj.thickness + plate_b_obj.thickness

                    total_k_axial, total_k_shear = BoltComponent.compute_stiffnesses(bolt, bg, grip_length)
                    
                    # Distribute total stiffness across all perimeter springs
                    k_axial_ind = total_k_axial / num_springs
                    k_shear_ind = total_k_shear / num_springs

                    bolt_spring_ids = []
                    for i in range(num_springs):
                        g_spring_id = global_spring_counter
                        na_id = nodes_a[i]
                        nb_id = nodes_b[i]
                        coords = [model.nodes[na_id].to_array(), model.nodes[nb_id].to_array()]

                        spring = SpringElement3D(
                            id=g_spring_id,
                            node_ids=[na_id, nb_id],
                            node_coords=coords,
                            k_axial=k_axial_ind,
                            k_shear=k_shear_ind
                        )
                        spring.spring_type = "bolt"
                        # Eurocode 3 Bolt Tension capacity formula
                        As = BoltComponent.get_tensile_area(bolt.diameter)
                        spring.f_tension_max = (0.9 * bg.fub * As) / 1.25

                        model.springs.append(spring)
                        bolt_spring_ids.append(g_spring_id)
                        global_spring_counter += 1

                    model.bolt_spring_map[bolt.id] = bolt_spring_ids

        # 3. Connect Plates with Weld Springs
        for weld in project.welds:
            if len(weld.connected_plates) != 2:
                continue
            
            p_a, p_b = weld.connected_plates[0], weld.connected_plates[1]
            if p_a not in plate_node_mapping or p_b not in plate_node_mapping:
                continue

            # Find nodes along the weld line for both plates
            # Weld line goes from start to end global coordinates
            w_start = weld.start.to_array()
            w_end = weld.end.to_array()
            w_len = np.linalg.norm(w_end - w_start)
            if w_len < 1.0:
                continue

            w_dir = (w_end - w_start) / w_len

            # Select nodes within 2.0 mm of the weld line segment
            def find_weld_nodes(plate_id: str) -> List[Tuple[float, int]]:
                res = []
                g_nodes_map = plate_node_mapping[plate_id]
                for local_nid, global_nid in g_nodes_map.items():
                    g_node = model.nodes[global_nid]
                    np_node = g_node.to_array()
                    
                    # Project node onto weld segment line
                    v = np_node - w_start
                    proj_t = np.dot(v, w_dir)
                    if 0.0 <= proj_t <= w_len:
                        perp_dist = np.linalg.norm(v - proj_t * w_dir)
                        if perp_dist < 3.0:  # 3 mm tolerance
                            res.append((proj_t, global_nid))
                res.sort() # Sort by position along the weld line
                return res

            nodes_weld_a = find_weld_nodes(p_a)
            nodes_weld_b = find_weld_nodes(p_b)

            # Match nodes on Plate A and Plate B by coordinate proximity along the weld line
            weld_spring_ids = []
            for t_a, na_id in nodes_weld_a:
                # Find closest node on Plate B by t-parameter
                if not nodes_weld_b:
                    break
                closest_idx = np.argmin([abs(t_b - t_a) for t_b, _ in nodes_weld_b])
                t_b, nb_id = nodes_weld_b[closest_idx]

                if abs(t_b - t_a) < 15.0:  # Match only if they are close along the weld line
                    # Calculate tributary length
                    # Roughly equal to spacing of nodes
                    trib_len = w_len / max(1, len(nodes_weld_a))
                    
                    k_axial, k_shear = WeldComponent.compute_stiffnesses(weld.throat_thickness, trib_len)

                    g_spring_id = global_spring_counter
                    coords = [model.nodes[na_id].to_array(), model.nodes[nb_id].to_array()]

                    spring = SpringElement3D(
                        id=g_spring_id,
                        node_ids=[na_id, nb_id],
                        node_coords=coords,
                        k_axial=k_axial,
                        k_shear=k_shear
                    )
                    spring.spring_type = "weld"

                    model.springs.append(spring)
                    weld_spring_ids.append(g_spring_id)
                    global_spring_counter += 1

            model.weld_spring_map[weld.id] = weld_spring_ids

        # 3.5. Generate Contact Springs between Overlapping Plates
        from shapely.geometry import Polygon, Point

        # Check all pairs of plates
        for idx1 in range(len(project.plates)):
            for idx2 in range(idx1 + 1, len(project.plates)):
                p1 = project.plates[idx1]
                p2 = project.plates[idx2]

                # Check if parallel: normal vectors axis_z dot product should be close to 1 or -1
                dot_normal = np.dot(p1.lcs.axis_z.to_array(), p2.lcs.axis_z.to_array())
                if abs(abs(dot_normal) - 1.0) > 1e-3:
                    continue

                # Check distance between planes
                orig1 = p1.lcs.origin.to_array()
                orig2 = p2.lcs.origin.to_array()
                v_diff = orig2 - orig1
                dist_planes = abs(np.dot(v_diff, p1.lcs.axis_z.to_array()))
                if dist_planes > 12.0:  # plates too far apart to be in contact
                    continue

                # We have candidate parallel plates. Check overlap of their 2D bounds.
                g_nodes_p1 = plate_node_mapping.get(p1.id, {})
                g_nodes_p2 = plate_node_mapping.get(p2.id, {})

                if not g_nodes_p1 or not g_nodes_p2:
                    continue

                # Construct Shapely Polygon for Plate 2
                p2_poly_coords = [(v.x, v.y) for v in p2.vertices_2d]
                if p2_poly_coords[0] != p2_poly_coords[-1]:
                    p2_poly_coords.append(p2_poly_coords[0])
                poly2 = Polygon(p2_poly_coords)

                # For each node on Plate 1, project to Plate 2 local space and check containment
                for local_nid1, global_nid1 in g_nodes_p1.items():
                    node1 = model.nodes[global_nid1]
                    pt3d_1 = node1.to_point3d()

                    # Project to Plate 2 local coordinate system
                    loc_pt2 = p2.lcs.transform_global_to_local(pt3d_1)
                    s_pt = Point(loc_pt2.x, loc_pt2.y)

                    if poly2.contains(s_pt) or poly2.boundary.contains(s_pt):
                        # Node 1 projects inside Plate 2!
                        # Find closest node on Plate 2 in global transverse coordinates
                        closest_gnid2 = None
                        min_dist = 1e9

                        pos1 = node1.to_array()
                        for local_nid2, global_nid2 in g_nodes_p2.items():
                            node2 = model.nodes[global_nid2]
                            pos2 = node2.to_array()

                            # Distance in the projection plane
                            diff = pos2 - pos1
                            proj_x = np.dot(diff, p1.lcs.axis_x.to_array())
                            proj_y = np.dot(diff, p1.lcs.axis_y.to_array())
                            dist_in_plane = np.sqrt(proj_x**2 + proj_y**2)

                            if dist_in_plane < min_dist:
                                min_dist = dist_in_plane
                                closest_gnid2 = global_nid2

                        # If a close node is found, connect with a contact spring
                        if closest_gnid2 is not None and min_dist < mesh_size * 0.75:
                            # Check if spring already exists
                            already_exists = False
                            for sp in model.springs:
                                if (sp.node_ids[0] == global_nid1 and sp.node_ids[1] == closest_gnid2) or \
                                   (sp.node_ids[0] == closest_gnid2 and sp.node_ids[1] == global_nid1):
                                    already_exists = True
                                    break

                            if not already_exists:
                                trib_area = 0.5 * mesh_size * mesh_size
                                k_contact = ContactComponent.compute_stiffness(p1.thickness, p2.thickness, trib_area)

                                spring = SpringElement3D(
                                    id=global_spring_counter,
                                    node_ids=[global_nid1, closest_gnid2],
                                    node_coords=[model.nodes[global_nid1].to_array(), model.nodes[closest_gnid2].to_array()],
                                    k_axial=k_contact,
                                    k_shear=0.0  # pure normal contact
                                )
                                spring.spring_type = "contact"
                                model.springs.append(spring)
                                global_spring_counter += 1


        # 4. Restraints and loads from member definitions
        # The member designated as `is_bearing` has its end nodes fully fixed.
        bearing_members = [m for m in project.members if m.is_bearing]
        if not bearing_members and project.members:
            # Fallback
            bearing_members = [project.members[0]]

        # Find nodes belonging to member plates
        # For simplicity, we can determine member plates by plate naming or geometric associations.
        # In a fully-implemented CBFEM: members represent beam sections, webs, flanges.
        # For our MVP: we assume the project defines the restrained plate and loaded plate.
        # Let's check which plate is at the support side (e.g. has 'base' or 'flange' or is designated as support)
        # We find the plate whose nodes are at the far boundary and fix them.
        # To be simple and robust: we check all plates. If a plate is connected to a member that is_bearing,
        # we fix the far edge nodes of that plate.
        # A far edge node is one that is far from the origin along the local coordinate system of the plate.
        # Let's write a simple rule: we look for plate nodes with minimum or maximum coordinate values and restrain them.
        # Even simpler: we fix all nodes of any plate whose ID starts with "support" or "base",
        # or the first plate if no other plates are fixed.
        # Let's fix the nodes on Plate A (first plate) if no bearing member is defined,
        # or the nodes belonging to plates linked to the bearing member.
        fixed_node_ids = set()
        
        # If there are members, we search for plates belonging to the bearing member
        # In our simplified schema, plates belong to members if they share coordinate spaces or naming.
        # Let's assume plates with id "PL_support" or "PL_base" are the bearing ones.
        # Let's define a robust rule: fix nodes that are close to the boundary (local X = min_x).
        for plate in project.plates:
            is_bearing_plate = False
            # Check if this plate belongs to the bearing member (by id match)
            for bm in bearing_members:
                if bm.id in plate.id or plate.id == "PL_base" or "support" in plate.id.lower() or len(project.plates) == 1:
                    is_bearing_plate = True
                    break
            
            if is_bearing_plate and plate.id in plate_node_mapping:
                g_nodes_map = plate_node_mapping[plate.id]
                coords = [model.nodes[gnid].to_array() for gnid in g_nodes_map.values()]
                min_x = min(c[0] for c in coords)
                
                # Fix nodes that lie on the left-most edge (within 2mm)
                for gnid in g_nodes_map.values():
                    g_node = model.nodes[gnid]
                    if abs(g_node.x - min_x) < 5.0:
                        model.boundary_conditions.append(BoundaryCondition(node_id=gnid, fixed_dofs=[True, True, True]))
                        fixed_node_ids.add(gnid)

        # 5. Apply Loads
        # Load combination: compute scaling factor for each load case
        # For simplicity, we apply the forces of the first LoadCase
        if project.load_cases:
            lcase = project.load_cases[0]
            for mload in lcase.member_loads:
                # Find nodes of the loaded member plates at the far edge (maximum local X coordinate)
                # Apply equivalent force distribution
                for plate in project.plates:
                    # Is this plate linked to the loaded member?
                    if mload.member_id in plate.id or "loaded" in plate.id.lower() or ("PL2" in plate.id and len(project.plates) > 1):
                        if plate.id in plate_node_mapping:
                            g_nodes_map = plate_node_mapping[plate.id]
                            coords = [model.nodes[gnid].to_array() for gnid in g_nodes_map.values()]
                            max_x = max(c[0] for c in coords)
                            
                            # End nodes to apply load
                            load_nodes = []
                            for gnid in g_nodes_map.values():
                                g_node = model.nodes[gnid]
                                if abs(g_node.x - max_x) < 5.0 and gnid not in fixed_node_ids:
                                    load_nodes.append(gnid)

                            if load_nodes:
                                num_load_nodes = len(load_nodes)
                                # Distribute axial force N along global X
                                fx_ind = mload.N / num_load_nodes
                                fy_ind = mload.Vy / num_load_nodes
                                fz_ind = mload.Vz / num_load_nodes

                                for gnid in load_nodes:
                                    model.loads.append(NodalLoad(
                                        node_id=gnid,
                                        fx=fx_ind,
                                        fy=fy_ind,
                                        fz=fz_ind
                                    ))

        return model
