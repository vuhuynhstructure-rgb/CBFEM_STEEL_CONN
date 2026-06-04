import numpy as np
from typing import List, Tuple, Optional
from steeljoint.geometry.kernel import Point2D, Point3D, Vector3D, LocalCoordinateSystem
from steeljoint.domain.plates import Plate
from steeljoint.domain.welds import WeldSegment
from steeljoint.domain.exceptions import GeometryError

def cut_plate_by_plane(plate: Plate, plane_point: Point3D, plane_normal: Vector3D) -> None:
    """
    Slices a 3D polygonal plate along a cutting plane.
    Discards the half-space in the negative direction of plane_normal.
    """
    # 1. Transform local 2D vertices to global 3D coordinates
    pts_glob = []
    for v in plate.vertices_2d:
        p_loc = Point3D(x=v.x, y=v.y, z=0.0)
        p_glob = plate.lcs.transform_local_to_global(p_loc)
        pts_glob.append(p_glob)
        
    p_arr = plane_point.to_array()
    n_arr = plane_normal.to_array()
    norm_n = np.linalg.norm(n_arr)
    if norm_n < 1e-12:
        raise GeometryError("Cutting plane normal cannot be a zero vector.")
    n_arr = n_arr / norm_n
    
    # 2. Calculate signed distances to plane
    dists = []
    for p in pts_glob:
        v_arr = p.to_array() - p_arr
        dists.append(float(np.dot(v_arr, n_arr)))
        
    # 3. Clip polygon (Sutherland-Hodgman)
    new_pts_glob = []
    n = len(pts_glob)
    for i in range(n):
        p_curr = pts_glob[i]
        p_next = pts_glob[(i + 1) % n]
        d_curr = dists[i]
        d_next = dists[(i + 1) % n]
        
        # Keep current vertex if it is in the positive half-space
        if d_curr >= -1e-5:
            new_pts_glob.append(p_curr)
            
        # Add intersection if edge crosses the plane
        if (d_curr > 1e-5 and d_next < -1e-5) or (d_curr < -1e-5 and d_next > 1e-5):
            t = d_curr / (d_curr - d_next)
            p_int_arr = p_curr.to_array() + t * (p_next.to_array() - p_curr.to_array())
            p_int = Point3D(x=p_int_arr[0], y=p_int_arr[1], z=p_int_arr[2])
            new_pts_glob.append(p_int)
            
    # Validate result
    if len(new_pts_glob) < 3:
        raise GeometryError(f"Plane cutting on plate '{plate.id}' resulted in an invalid/empty polygon.")
        
    # 4. Transform kept global points back to local 2D space of the plate
    new_vertices_2d = []
    for p in new_pts_glob:
        p_loc = plate.lcs.transform_global_to_local(p)
        new_vertices_2d.append(Point2D(x=p_loc.x, y=p_loc.y))
        
    plate.vertices_2d = new_vertices_2d


def _find_polygon_line_intersection_segment(
    poly: List[Point2D], 
    origin_loc: Point2D, 
    dir_loc: Point2D
) -> Optional[Tuple[float, float]]:
    """
    Finds the parameters (t_min, t_max) where the local 2D line:
    L(t) = origin_loc + t * dir_loc
    intersects and lies inside the local 2D convex polygon.
    """
    t_vals = []
    n = len(poly)
    
    p0 = origin_loc.to_array()
    d = dir_loc.to_array()
    
    for i in range(n):
        v1 = poly[i].to_array()
        v2 = poly[(i + 1) % n].to_array()
        
        # Edge segment vector
        edge = v2 - v1
        # Check intersection of line and edge
        # L(t) = v1 + s * edge -> p0 + t*d = v1 + s*edge
        # Solve: [d, -edge] * [t, s]^T = v1 - p0
        A = np.column_stack((d, -edge))
        if np.abs(np.linalg.det(A)) < 1e-9:
            # Parallel or collinear
            continue
            
        sol = np.linalg.solve(A, v1 - p0)
        t_sol, s_sol = sol[0], sol[1]
        
        if 0.0 - 1e-5 <= s_sol <= 1.0 + 1e-5:
            t_vals.append(t_sol)
            
    if len(t_vals) < 2:
        # Check if line lies completely inside (rare, but check just in case)
        return None
        
    return min(t_vals), max(t_vals)


def calculate_plates_intersection_segment(
    plate1: Plate, 
    plate2: Plate
) -> Optional[Tuple[Point3D, Point3D]]:
    """
    Calculates the 3D start and end points of the intersection line segment between two plates.
    """
    # 1. Plane equations: point on plane and normal vector
    # Plate 1 plane
    p1 = plate1.lcs.origin
    n1 = plate1.lcs.axis_z
    
    # Plate 2 plane
    p2 = plate2.lcs.origin
    n2 = plate2.lcs.axis_z
    
    # Check if planes are parallel
    n1_arr = n1.to_array()
    n2_arr = n2.to_array()
    cross_d = np.cross(n1_arr, n2_arr)
    len_cross = np.linalg.norm(cross_d)
    if len_cross < 1e-4:
        return None  # Parallel planes
        
    # Intersection line direction
    d_arr = cross_d / len_cross
    
    # Find a point on the intersection line
    # Solve system: [n1^T, n2^T, d^T]^T * P = [n1.p1, n2.p2, 0]^T
    M = np.vstack((n1_arr, n2_arr, d_arr))
    rhs = np.array([np.dot(n1_arr, p1.to_array()), np.dot(n2_arr, p2.to_array()), 0.0])
    p_line_arr = np.linalg.solve(M, rhs)
    
    line_origin = Point3D(x=p_line_arr[0], y=p_line_arr[1], z=p_line_arr[2])
    line_dir = Vector3D(x=d_arr[0], y=d_arr[1], z=d_arr[2])
    
    # 2. Project intersection line to Plate 1 local plane and clip against Plate 1 polygon
    # Transform line origin and direction to Plate 1 local space
    # origin_loc = plate1.lcs.transform_global_to_local(line_origin)
    # direction_loc = rotated local vector
    p_line_loc1 = plate1.lcs.transform_global_to_local(line_origin)
    p_dir_loc1_glob = Point3D(x=line_origin.x + line_dir.x, y=line_origin.y + line_dir.y, z=line_origin.z + line_dir.z)
    p_dir_loc1_loc = plate1.lcs.transform_global_to_local(p_dir_loc1_glob)
    
    dir_loc1 = Point2D(x=p_dir_loc1_loc.x - p_line_loc1.x, y=p_dir_loc1_loc.y - p_line_loc1.y)
    origin_loc1 = Point2D(x=p_line_loc1.x, y=p_line_loc1.y)
    
    seg1 = _find_polygon_line_intersection_segment(plate1.vertices_2d, origin_loc1, dir_loc1)
    if not seg1:
        return None
        
    # 3. Project intersection line to Plate 2 local plane and clip against Plate 2 polygon
    p_line_loc2 = plate2.lcs.transform_global_to_local(line_origin)
    p_dir_loc2_glob = Point3D(x=line_origin.x + line_dir.x, y=line_origin.y + line_dir.y, z=line_origin.z + line_dir.z)
    p_dir_loc2_loc = plate2.lcs.transform_global_to_local(p_dir_loc2_glob)
    
    dir_loc2 = Point2D(x=p_dir_loc2_loc.x - p_line_loc2.x, y=p_dir_loc2_loc.y - p_line_loc2.y)
    origin_loc2 = Point2D(x=p_line_loc2.x, y=p_line_loc2.y)
    
    seg2 = _find_polygon_line_intersection_segment(plate2.vertices_2d, origin_loc2, dir_loc2)
    if not seg2:
        return None
        
    # 4. Find overlap interval of parameters t
    t_start = max(seg1[0], seg2[0])
    t_end = min(seg1[1], seg2[1])
    
    if t_start >= t_end - 1e-3:
        return None  # No physical overlap
        
    # Calculate global coordinates
    start_arr = p_line_arr + t_start * d_arr
    end_arr = p_line_arr + t_end * d_arr
    
    start_pt = Point3D(x=start_arr[0], y=start_arr[1], z=start_arr[2])
    end_pt = Point3D(x=end_arr[0], y=end_arr[1], z=end_arr[2])
    
    return start_pt, end_pt


def auto_weld_plates(
    plate1: Plate, 
    plate2: Plate, 
    weld_id: str, 
    thickness: float = 6.0
) -> Optional[WeldSegment]:
    """
    Calculates the intersection line segment between plate1 and plate2 in 3D,
    and returns a WeldSegment connecting them along the intersection segment.
    """
    seg = calculate_plates_intersection_segment(plate1, plate2)
    if not seg:
        return None
        
    return WeldSegment(
        id=weld_id,
        start=seg[0],
        end=seg[1],
        throat_thickness=thickness,
        connected_plates=[plate1.id, plate2.id]
    )
