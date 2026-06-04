from enum import Enum
from typing import Dict, Any
from steeljoint.domain.exceptions import UnitError

class LengthUnit(str, Enum):
    MM = "mm"
    M = "m"

class ForceUnit(str, Enum):
    N = "N"
    KN = "kN"

class StressUnit(str, Enum):
    MPA = "MPa"
    GPA = "GPa"

class MomentUnit(str, Enum):
    NMM = "Nmm"
    KNM = "kNm"

class UnitSystem:
    """Manages internal and external unit systems."""
    # Internal base units: length in mm, force in N, stress in MPa (N/mm2), moment in Nmm.
    
    @staticmethod
    def to_internal_length(value: float, from_unit: LengthUnit) -> float:
        if from_unit == LengthUnit.MM:
            return float(value)
        elif from_unit == LengthUnit.M:
            return float(value) * 1000.0
        raise UnitError(f"Unsupported length unit: {from_unit}")

    @staticmethod
    def to_internal_force(value: float, from_unit: ForceUnit) -> float:
        if from_unit == ForceUnit.N:
            return float(value)
        elif from_unit == ForceUnit.KN:
            return float(value) * 1000.0
        raise UnitError(f"Unsupported force unit: {from_unit}")

    @staticmethod
    def to_internal_stress(value: float, from_unit: StressUnit) -> float:
        if from_unit == StressUnit.MPA:
            return float(value)
        elif from_unit == StressUnit.GPA:
            return float(value) * 1000.0
        raise UnitError(f"Unsupported stress unit: {from_unit}")

    @staticmethod
    def to_internal_moment(value: float, from_unit: MomentUnit) -> float:
        if from_unit == MomentUnit.NMM:
            return float(value)
        elif from_unit == MomentUnit.KNM:
            return float(value) * 1000000.0
        raise UnitError(f"Unsupported moment unit: {from_unit}")

    @staticmethod
    def from_internal_length(value: float, to_unit: LengthUnit) -> float:
        if to_unit == LengthUnit.MM:
            return float(value)
        elif to_unit == LengthUnit.M:
            return float(value) / 1000.0
        raise UnitError(f"Unsupported length unit: {to_unit}")

    @staticmethod
    def from_internal_force(value: float, to_unit: ForceUnit) -> float:
        if to_unit == ForceUnit.N:
            return float(value)
        elif to_unit == ForceUnit.KN:
            return float(value) / 1000.0
        raise UnitError(f"Unsupported force unit: {to_unit}")

    @staticmethod
    def from_internal_stress(value: float, to_unit: StressUnit) -> float:
        if to_unit == StressUnit.MPA:
            return float(value)
        elif to_unit == StressUnit.GPA:
            return float(value) / 1000.0
        raise UnitError(f"Unsupported stress unit: {to_unit}")

    @staticmethod
    def from_internal_moment(value: float, to_unit: MomentUnit) -> float:
        if to_unit == MomentUnit.NMM:
            return float(value)
        elif to_unit == MomentUnit.KNM:
            return float(value) / 1000000.0
        raise UnitError(f"Unsupported moment unit: {to_unit}")
