import pytest
from pydantic import ValidationError
from steeljoint.domain.units import UnitSystem, LengthUnit, ForceUnit, StressUnit, MomentUnit
from steeljoint.domain.materials import MaterialSteel, BoltGrade
from steeljoint.domain.plates import Plate
from steeljoint.geometry.kernel import Point2D

def test_unit_conversions():
    # Length conversions
    assert UnitSystem.to_internal_length(1.5, LengthUnit.M) == 1500.0
    assert UnitSystem.to_internal_length(25.4, LengthUnit.MM) == 25.4
    assert UnitSystem.from_internal_length(1500.0, LengthUnit.M) == 1.5

    # Force conversions
    assert UnitSystem.to_internal_force(10.0, ForceUnit.KN) == 10000.0
    assert UnitSystem.to_internal_force(50.0, ForceUnit.N) == 50.0
    assert UnitSystem.from_internal_force(10000.0, ForceUnit.KN) == 10.0

    # Stress conversions
    assert UnitSystem.to_internal_stress(235.0, StressUnit.MPA) == 235.0
    assert UnitSystem.to_internal_stress(210.0, StressUnit.GPA) == 210000.0
    assert UnitSystem.from_internal_stress(210000.0, StressUnit.GPA) == 210.0

def test_material_steel_validation():
    # Valid steel
    steel = MaterialSteel(id="S235", name="S235 JR", fy=235.0, fu=360.0)
    assert steel.fy == 235.0
    assert steel.E == 210000.0

    # fu < fy should raise validation error
    with pytest.raises(ValidationError):
        MaterialSteel(id="S_bad", name="Bad Steel", fy=355.0, fu=300.0)

    # Negative modulus should raise validation error
    with pytest.raises(ValidationError):
        MaterialSteel(id="S_bad", name="Bad Steel", fy=235.0, fu=360.0, E=-10.0)

def test_plate_thickness_validation():
    vertices = [Point2D(x=0, y=0), Point2D(x=100, y=0), Point2D(x=100, y=100)]
    
    # Valid plate
    plate = Plate(id="PL1", thickness=10.0, material_id="S235", vertices_2d=vertices)
    assert plate.thickness == 10.0

    # Negative thickness should raise error
    with pytest.raises(ValidationError):
        Plate(id="PL_bad", thickness=-5.0, material_id="S235", vertices_2d=vertices)

    # Less than 3 vertices should raise error
    with pytest.raises(ValidationError):
        Plate(id="PL_bad", thickness=10.0, material_id="S235", vertices_2d=[Point2D(x=0, y=0)])
