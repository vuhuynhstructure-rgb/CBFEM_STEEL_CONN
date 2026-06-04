from abc import ABC, abstractmethod
from steeljoint.domain.bolts import Bolt
from steeljoint.domain.materials import BoltGrade, MaterialSteel
from steeljoint.domain.plates import Plate
from steeljoint.domain.welds import WeldSegment
from steeljoint.domain.result import ComponentCheckResult

class DesignCode(ABC):
    """Abstract interface representing standard engineering code design checks."""

    @abstractmethod
    def check_bolt_tension(self, bolt: Bolt, grade: BoltGrade, force: float) -> ComponentCheckResult:
        pass

    @abstractmethod
    def check_bolt_shear(self, bolt: Bolt, grade: BoltGrade, force: float) -> ComponentCheckResult:
        pass

    @abstractmethod
    def check_bolt_combined(self, bolt: Bolt, grade: BoltGrade, tension_force: float, shear_force: float) -> ComponentCheckResult:
        pass

    @abstractmethod
    def check_weld(self, weld: WeldSegment, material: MaterialSteel, max_stress: float) -> ComponentCheckResult:
        pass

    @abstractmethod
    def check_plate_yield(self, plate: Plate, material: MaterialSteel, max_stress: float) -> ComponentCheckResult:
        pass

    @abstractmethod
    def check_plate_plastic_strain(self, plate: Plate, material: MaterialSteel, max_peeq: float) -> ComponentCheckResult:
        pass

    @abstractmethod
    def check_bearing(self, bolt: Bolt, plate: Plate, force: float) -> ComponentCheckResult:
        pass
