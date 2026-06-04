import pytest
from pydantic import ValidationError
from steeljoint.geometry.kernel import Point2D, Point3D, Vector3D, LocalCoordinateSystem
from steeljoint.domain.plates import Plate
from steeljoint.domain.bolts import Bolt
from steeljoint.geometry.validation import GeometryValidator
from steeljoint.domain.exceptions import GeometryError
from steeljoint.geometry.operations import cut_plate_by_plane, calculate_plates_intersection_segment, auto_weld_plates
from steeljoint.domain.welds import WeldSegment

def test_lcs_transform():
    # Define an LCS rotated 90 degrees around Z axis, origin at (100, 200, 0)
    # x_local = (0, 1, 0)
    # y_local = (-1, 0, 0)
    # z_local = (0, 0, 1)
    lcs = LocalCoordinateSystem(
        origin=Point3D(x=100.0, y=200.0, z=0.0),
        axis_x=Vector3D(x=0.0, y=1.0, z=0.0),
        axis_y=Vector3D(x=-1.0, y=0.0, z=0.0),
        axis_z=Vector3D(x=0.0, y=0.0, z=1.0)
    )

    # Global point (100, 250, 10) should be local (50, 0, 10)
    # x_loc = (p_glob - origin) . axis_x = (0, 50, 10) . (0, 1, 0) = 50
    # y_loc = (p_glob - origin) . axis_y = (0, 50, 10) . (-1, 0, 0) = 0
    # z_loc = (p_glob - origin) . axis_z = (0, 50, 10) . (0, 0, 1) = 10
    p_glob = Point3D(x=100.0, y=250.0, z=10.0)
    p_loc = lcs.transform_global_to_local(p_glob)
    assert pytest.approx(p_loc.x) == 50.0
    assert pytest.approx(p_loc.y) == 0.0
    assert pytest.approx(p_loc.z) == 10.0

    # Transforming back
    p_glob_back = lcs.transform_local_to_global(p_loc)
    assert pytest.approx(p_glob_back.x) == 100.0
    assert pytest.approx(p_glob_back.y) == 250.0
    assert pytest.approx(p_glob_back.z) == 10.0

def test_polygon_validation():
    # Rectangular plate
    vertices = [Point2D(x=0, y=0), Point2D(x=100, y=0), Point2D(x=100, y=50), Point2D(x=0, y=50)]
    plate = Plate(id="PL1", thickness=10.0, material_id="S235", vertices_2d=vertices)
    # This is a valid polygon
    GeometryValidator.validate_plate_polygon(plate)

    # Self-intersecting polygon (bowtie shape)
    vertices_bowtie = [Point2D(x=0, y=0), Point2D(x=100, y=100), Point2D(x=100, y=0), Point2D(x=0, y=100)]
    plate_bowtie = Plate(id="PL_bad", thickness=10.0, material_id="S235", vertices_2d=vertices_bowtie)
    with pytest.raises(GeometryError):
        GeometryValidator.validate_plate_polygon(plate_bowtie)

def test_bolt_spacing_and_containment():
    vertices = [Point2D(x=0, y=0), Point2D(x=100, y=0), Point2D(x=100, y=100), Point2D(x=0, y=100)]
    plate = Plate(id="PL1", thickness=10.0, material_id="S235", vertices_2d=vertices)

    # Bolt inside, far from edge (diameter = 16, min edge = 19.2)
    # Position in local coordinates: (50, 50, 0), global (50, 50, 0)
    bolt1 = Bolt(id="B1", diameter=16.0, grade_id="8.8", position=Point3D(x=50.0, y=50.0, z=0.0), connected_plates=["PL1", "PL2"])
    valid, msg = GeometryValidator.check_bolt_position(bolt1, plate)
    assert valid is True

    # Bolt outside
    bolt2 = Bolt(id="B2", diameter=16.0, grade_id="8.8", position=Point3D(x=150.0, y=50.0, z=0.0), connected_plates=["PL1", "PL2"])
    valid, msg = GeometryValidator.check_bolt_position(bolt2, plate)
    assert valid is False
    assert "outside" in msg

    # Bolt too close to edge: edge is x=100, bolt is at x=95, distance=5mm < 1.2*16 = 19.2mm
    bolt3 = Bolt(id="B3", diameter=16.0, grade_id="8.8", position=Point3D(x=95.0, y=50.0, z=0.0), connected_plates=["PL1", "PL2"])
    valid, msg = GeometryValidator.check_bolt_position(bolt3, plate)
    assert valid is False
    assert "too close to plate" in msg

    # Spacing check: bolt1 and bolt3 distance is 45mm, min spacing = 2.2 * 16 = 35.2mm -> should be OK.
    # Bolt4 is at (50, 55, 0), distance=5mm < 35.2 -> should trigger warning
    bolt4 = Bolt(id="B4", diameter=16.0, grade_id="8.8", position=Point3D(x=50.0, y=55.0, z=0.0), connected_plates=["PL1", "PL2"])
    warnings = GeometryValidator.check_bolt_spacing([bolt1, bolt4])
    assert len(warnings) == 1
    assert "too close" in warnings[0]

def test_advanced_geometry_ops():
    # 1. Test cut_plate_by_plane with a bevel cut
    vertices = [Point2D(x=0.0, y=0.0), Point2D(x=200.0, y=0.0), Point2D(x=200.0, y=200.0), Point2D(x=0.0, y=200.0)]
    lcs = LocalCoordinateSystem(
        origin=Point3D(x=10.0, y=0.0, z=0.0),
        axis_x=Vector3D(x=0.0, y=1.0, z=0.0), # local x along global Y
        axis_y=Vector3D(x=0.0, y=0.0, z=1.0), # local y along global Z
        axis_z=Vector3D(x=1.0, y=0.0, z=0.0)
    )
    plate1 = Plate(id="PL_gusset", thickness=10.0, material_id="S235", vertices_2d=vertices, lcs=lcs)
    
    # Plane cuts at global (10.0, 150.0, 150.0) with normal (0.0, -1.0, -1.0)
    plane_point = Point3D(x=10.0, y=150.0, z=150.0)
    plane_normal = Vector3D(x=0.0, y=-1.0, z=-1.0)
    
    cut_plate_by_plane(plate1, plane_point, plane_normal)
    
    # Verify vertices are sliced (expect 5 vertices)
    assert len(plate1.vertices_2d) == 5
    # Verify the top-right (200,200) was removed and replaced by intersection points
    # (200, 100) and (100, 200)
    xs = [v.x for v in plate1.vertices_2d]
    ys = [v.y for v in plate1.vertices_2d]
    assert 200.0 not in [x for x, y in zip(xs, ys) if y == 200.0 and x == 200.0]
    
    # 2. Test calculate_plates_intersection_segment and auto_weld_plates
    # Plate 2 is perpendicular to Plate 1
    lcs2 = LocalCoordinateSystem(
        origin=Point3D(x=5.0, y=50.0, z=50.0),
        axis_x=Vector3D(x=1.0, y=0.0, z=0.0),
        axis_y=Vector3D(x=0.0, y=0.0, z=1.0),
        axis_z=Vector3D(x=0.0, y=1.0, z=0.0)
    )
    vertices2 = [Point2D(x=0.0, y=0.0), Point2D(x=100.0, y=0.0), Point2D(x=100.0, y=80.0), Point2D(x=0.0, y=80.0)]
    plate2 = Plate(id="PL_brace", thickness=10.0, material_id="S235", vertices_2d=vertices2, lcs=lcs2)
    
    seg = calculate_plates_intersection_segment(plate1, plate2)
    assert seg is not None
    # We expect intersection at X=10, Y=50, Z from 50 to 130
    p_start, p_end = seg
    assert pytest.approx(p_start.x) == 10.0
    assert pytest.approx(p_start.y) == 50.0
    assert pytest.approx(p_start.z) == 50.0
    assert pytest.approx(p_end.x) == 10.0
    assert pytest.approx(p_end.y) == 50.0
    assert pytest.approx(p_end.z) == 130.0
    
    # Test auto_weld_plates
    weld = auto_weld_plates(plate1, plate2, "W1", thickness=6.0)
    assert weld is not None
    assert weld.id == "W1"
    assert pytest.approx(weld.start.x) == 10.0
    assert pytest.approx(weld.start.y) == 50.0
    assert pytest.approx(weld.start.z) == 50.0
    assert pytest.approx(weld.end.x) == 10.0
    assert pytest.approx(weld.end.y) == 50.0
    assert pytest.approx(weld.end.z) == 130.0
    assert weld.connected_plates == ["PL_gusset", "PL_brace"]
