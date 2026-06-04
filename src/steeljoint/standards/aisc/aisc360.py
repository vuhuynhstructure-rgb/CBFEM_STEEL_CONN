import numpy as np
from steeljoint.standards.base import DesignCode
from steeljoint.domain.bolts import Bolt
from steeljoint.domain.materials import BoltGrade, MaterialSteel
from steeljoint.domain.plates import Plate
from steeljoint.domain.welds import WeldSegment
from steeljoint.domain.result import ComponentCheckResult, CheckStatus
from steeljoint.cbfem.component_bolt import BoltComponent

class AiscPreliminary(DesignCode):
    """Preliminary AISC 360-16 design checking equations (LRFD methodology)."""

    def check_bolt_tension(self, bolt: Bolt, grade: BoltGrade, force: float) -> ComponentCheckResult:
        # Gross area Ab = pi * d^2 / 4
        Ab = np.pi * bolt.diameter**2 / 4.0
        phi = 0.75
        
        # Nominal tensile stress Fnt ~ 0.75 * fub
        Fnt = 0.75 * grade.fub
        capacity = phi * Fnt * Ab
        
        utilization = abs(force) / capacity
        status = CheckStatus.PASS if utilization <= 1.0 else CheckStatus.FAIL

        return ComponentCheckResult(
            object_id=bolt.id,
            check_name="Bolt Tension (AISC 360 J3.6)",
            demand=abs(force),
            capacity=capacity,
            utilization=utilization,
            unit="N",
            status=status,
            clause_ref="AISC 360-16 Section J3.6",
            formula_ref="phi * R_n = phi * F_nt * A_b",
            notes="LRFD check using nominal tensile strength (Fnt = 0.75 * fub)."
        )

    def check_bolt_shear(self, bolt: Bolt, grade: BoltGrade, force: float) -> ComponentCheckResult:
        Ab = np.pi * bolt.diameter**2 / 4.0
        phi = 0.75
        
        # Nominal shear stress Fnv ~ 0.45 * fub (conservatively assuming threads are not excluded)
        Fnv = 0.45 * grade.fub
        capacity = phi * Fnv * Ab
        
        utilization = abs(force) / capacity
        status = CheckStatus.PASS if utilization <= 1.0 else CheckStatus.FAIL

        return ComponentCheckResult(
            object_id=bolt.id,
            check_name="Bolt Shear (AISC 360 J3.6)",
            demand=abs(force),
            capacity=capacity,
            utilization=utilization,
            unit="N",
            status=status,
            clause_ref="AISC 360-16 Section J3.6",
            formula_ref="phi * R_n = phi * F_nv * A_b",
            notes="Assumes threads are in the shear plane (conservative)."
        )

    def check_bolt_combined(self, bolt: Bolt, grade: BoltGrade, tension_force: float, shear_force: float) -> ComponentCheckResult:
        res_t = self.check_bolt_tension(bolt, grade, tension_force)
        res_v = self.check_bolt_shear(bolt, grade, shear_force)

        # Interaction equation (ellipse approximation): (ft / phi*Fnt)^2 + (fv / phi*Fnv)^2 <= 1.0
        utilization = (res_t.demand / res_t.capacity)**2 + (res_v.demand / res_v.capacity)**2
        utilization = np.sqrt(utilization)
        status = CheckStatus.PASS if utilization <= 1.0 else CheckStatus.FAIL

        return ComponentCheckResult(
            object_id=bolt.id,
            check_name="Bolt Combined Tension & Shear",
            demand=utilization,
            capacity=1.0,
            utilization=utilization,
            unit="Ratio",
            status=status,
            clause_ref="AISC 360-16 Section J3.7",
            formula_ref="(f_t / phi*F_nt)^2 + (f_v / phi*F_nv)^2 <= 1.0",
            notes="Interaction check representing combined axial tension and shear."
        )

    def check_weld(self, weld: WeldSegment, material: MaterialSteel, max_stress: float) -> ComponentCheckResult:
        phi = 0.75
        # Weld electrode tensile strength F_EXX (we assume E70 electrode, F_EXX = 482 MPa = 70 ksi)
        F_EXX = 482.0
        
        # phi * Rn = phi * 0.60 * F_EXX
        capacity = phi * 0.60 * F_EXX
        utilization = max_stress / capacity
        status = CheckStatus.PASS if utilization <= 1.0 else CheckStatus.FAIL

        return ComponentCheckResult(
            object_id=weld.id,
            check_name="Fillet Weld Strength Check",
            demand=max_stress,
            capacity=capacity,
            utilization=utilization,
            unit="MPa",
            status=status,
            clause_ref="AISC 360-16 Section J2.4",
            formula_ref="phi * F_w = phi * 0.60 * F_EXX",
            notes="LRFD fillet weld check using standard E70 electrode values."
        )

    def check_plate_yield(self, plate: Plate, material: MaterialSteel, max_stress: float) -> ComponentCheckResult:
        phi = 0.90
        capacity = phi * material.fy
        utilization = max_stress / capacity
        status = CheckStatus.PASS if utilization <= 1.0 else CheckStatus.FAIL

        return ComponentCheckResult(
            object_id=plate.id,
            check_name="Plate Yield Stress Check",
            demand=max_stress,
            capacity=capacity,
            utilization=utilization,
            unit="MPa",
            status=status,
            clause_ref="AISC 360-16 Section J4.1",
            formula_ref="sigma_vm <= phi * F_y",
            notes="Checks maximum von Mises stress on the plate against 90% of yield strength."
        )

    def check_plate_plastic_strain(self, plate: Plate, material: MaterialSteel, max_peeq: float) -> ComponentCheckResult:
        # AISC 360 Appendix 1 and commercial standards generally limit plastic strain to 5% (0.05)
        capacity = 0.05
        utilization = max_peeq / capacity
        status = CheckStatus.PASS if utilization <= 1.0 else CheckStatus.FAIL

        return ComponentCheckResult(
            object_id=plate.id,
            check_name="Plate Plastic Strain Check (AISC Appendix 1)",
            demand=max_peeq,
            capacity=capacity,
            utilization=utilization,
            unit="Ratio",
            status=status,
            clause_ref="AISC 360-16 Appendix 1",
            formula_ref="eps_peeq <= 5.0%",
            notes="Equivalent plastic strain check with standard 5% limit."
        )

    def check_bearing(self, bolt: Bolt, plate: Plate, force: float) -> ComponentCheckResult:
        # phi * Rn = phi * 2.4 * d * t * Fu
        phi = 0.75
        fu = 360.0  # Conservative S235 Fu fallback
        capacity = phi * 2.4 * bolt.diameter * plate.thickness * fu
        utilization = abs(force) / capacity
        status = CheckStatus.PRELIMINARY

        return ComponentCheckResult(
            object_id=f"{bolt.id}_{plate.id}",
            check_name="Plate Bearing (AISC J3.10)",
            demand=abs(force),
            capacity=capacity,
            utilization=utilization,
            unit="N",
            status=status,
            clause_ref="AISC 360-16 Section J3.10",
            formula_ref="phi * R_n = phi * 2.4 * d * t * F_u",
            notes="Preliminary LRFD bearing calculation."
        )
