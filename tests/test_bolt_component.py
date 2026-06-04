import pytest
from steeljoint.domain.bolts import Bolt
from steeljoint.domain.materials import BoltGrade
from steeljoint.geometry.kernel import Point3D
from steeljoint.cbfem.component_bolt import BoltComponent

def test_bolt_tensile_area():
    # M16 Bolt: gross area = pi/4 * 16^2 = 201.06 mm2
    # Tensile area ~ 0.78 * 201.06 = 156.8 mm2
    As = BoltComponent.get_tensile_area(16.0)
    assert pytest.approx(As, rel=1e-3) == 156.828

def test_bolt_stiffness_calculation():
    bolt = Bolt(
        id="B1", 
        diameter=20.0, 
        grade_id="8.8", 
        position=Point3D(x=0, y=0, z=0), 
        connected_plates=["PL1", "PL2"]
    )
    grade = BoltGrade(id="8.8", name="Grade 8.8", fyb=640.0, fub=800.0)
    
    # Grip length 20mm
    k_axial, k_shear = BoltComponent.compute_stiffnesses(bolt, grade, grip_length=20.0)
    
    # As = 0.78 * (pi/4 * 20^2) = 245.04 mm2
    # K_axial = E * As / L = 210000 * 245.04 / 20 = 2,572,964 N/mm
    assert pytest.approx(k_axial, rel=1e-3) == 2572964.38
    assert pytest.approx(k_shear) == 0.5 * k_axial
