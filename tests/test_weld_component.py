import pytest
from steeljoint.cbfem.component_weld import WeldComponent

def test_weld_stiffness():
    # Fillet weld throat thickness a = 6mm, tributary length 10mm
    # E = 210000 MPa, G = 80769.23 MPa, deformation length = 2.0 mm
    # K_axial = E * a * L_trib / L_def = 210000 * 6 * 10 / 2 = 6,300,000 N/mm
    # K_shear = G * a * L_trib / L_def = 80769.23 * 6 * 10 / 2 = 2,423,077 N/mm
    k_axial, k_shear = WeldComponent.compute_stiffnesses(throat_thickness=6.0, tributary_length=10.0)
    
    assert pytest.approx(k_axial) == 6300000.0
    assert pytest.approx(k_shear, rel=1e-3) == 2423077.0
