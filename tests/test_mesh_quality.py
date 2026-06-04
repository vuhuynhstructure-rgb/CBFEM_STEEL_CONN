import pytest
from steeljoint.geometry.kernel import Point2D, Point3D
from steeljoint.domain.plates import Plate
from steeljoint.domain.bolts import Bolt
from steeljoint.meshing.plate_mesher import PlateMesher
from steeljoint.meshing.mesh_quality import MeshQualityChecker

def test_rectangular_plate_mesher():
    # Define a 100x100 square plate, thickness 10mm
    vertices = [
        Point2D(x=0.0, y=0.0),
        Point2D(x=100.0, y=0.0),
        Point2D(x=100.0, y=100.0),
        Point2D(x=0.0, y=100.0)
    ]
    plate = Plate(id="PL1", thickness=10.0, material_id="S235", vertices_2d=vertices)
    
    # Mesh size 30.0 mm (coarse)
    mesh = PlateMesher.generate_mesh(plate, mesh_size=30.0)
    
    assert len(mesh.nodes) > 4
    assert len(mesh.elements) > 2
    
    # Verify nodes are transformed correctly (LCS origin at 0,0,0 and orientation unit)
    for node in mesh.nodes:
        assert 0.0 <= node.x <= 100.0
        assert 0.0 <= node.y <= 100.0
        assert node.z == 0.0

def test_mesher_with_bolt_hole():
    vertices = [
        Point2D(x=0.0, y=0.0),
        Point2D(x=100.0, y=0.0),
        Point2D(x=100.0, y=100.0),
        Point2D(x=0.0, y=100.0)
    ]
    plate = Plate(id="PL1", thickness=10.0, material_id="S235", vertices_2d=vertices)
    
    # Add a bolt in the middle: (50, 50, 0)
    bolt = Bolt(
        id="B1", 
        diameter=16.0, 
        grade_id="8.8", 
        position=Point3D(x=50.0, y=50.0, z=0.0), 
        connected_plates=["PL1", "PL2"]
    )
    
    mesh = PlateMesher.generate_mesh(plate, bolts=[bolt], mesh_size=20.0)
    
    # No node should lie inside the bolt hole area (radius = 9mm)
    for node in mesh.nodes:
        dist_to_center = ((node.x - 50.0)**2 + (node.y - 50.0)**2)**0.5
        assert dist_to_center > 8.9  # Clearance hole is d+2 = 18mm diameter -> 9.0mm radius

def test_triangle_quality_computations():
    # Equilateral triangle
    p1 = [0.0, 0.0]
    p2 = [10.0, 0.0]
    p3 = [5.0, 10.0 * (3.0**0.5) / 2.0]
    area, angles = MeshQualityChecker.compute_triangle_area_and_angles(p1, p2, p3)
    assert pytest.approx(area) == 43.30127
    for ang in angles:
        assert pytest.approx(ang) == 60.0
