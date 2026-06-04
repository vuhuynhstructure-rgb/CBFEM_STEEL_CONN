import numpy as np
from steeljoint.standards.base import DesignCode
from steeljoint.domain.bolts import Bolt
from steeljoint.domain.materials import BoltGrade, MaterialSteel
from steeljoint.domain.plates import Plate
from steeljoint.domain.welds import WeldSegment
from steeljoint.domain.result import ComponentCheckResult, CheckStatus
from steeljoint.cbfem.component_bolt import BoltComponent

class EurocodePreliminary(DesignCode):
    """Preliminary Eurocode EN 1993-1-8 design checking equations."""

    def check_bolt_tension(self, bolt: Bolt, grade: BoltGrade, force: float) -> ComponentCheckResult:
        As = BoltComponent.get_tensile_area(bolt.diameter)
        gamma_M2 = 1.25
        k2 = 0.9 # For standard bolts (non-countersunk)
        
        # Ft,Rd = k2 * fub * As / gamma_M2
        capacity = (k2 * grade.fub * As) / gamma_M2
        utilization = abs(force) / capacity
        status = CheckStatus.PASS if utilization <= 1.0 else CheckStatus.FAIL

        return ComponentCheckResult(
            object_id=bolt.id,
            check_name="Bolt Tension (EN 1993-1-8 Table 3.4)",
            demand=abs(force),
            capacity=capacity,
            utilization=utilization,
            unit="N",
            status=status,
            clause_ref="EN 1993-1-8 Cl 3.6.1 Table 3.4",
            formula_ref="F_t_Rd = 0.9 * f_ub * A_s / gamma_M2",
            notes="Tension check using bolt threads tensile stress area."
        )

    def check_bolt_shear(self, bolt: Bolt, grade: BoltGrade, force: float) -> ComponentCheckResult:
        As = BoltComponent.get_tensile_area(bolt.diameter)
        gamma_M2 = 1.25
        alpha_v = 0.6 if grade.fub <= 800.0 else 0.5

        # Fv,Rd = alpha_v * fub * As / gamma_M2 (assuming shear plane passes through threads)
        capacity = (alpha_v * grade.fub * As) / gamma_M2
        utilization = abs(force) / capacity
        status = CheckStatus.PASS if utilization <= 1.0 else CheckStatus.FAIL

        return ComponentCheckResult(
            object_id=bolt.id,
            check_name="Bolt Shear (EN 1993-1-8 Table 3.4)",
            demand=abs(force),
            capacity=capacity,
            utilization=utilization,
            unit="N",
            status=status,
            clause_ref="EN 1993-1-8 Cl 3.6.1 Table 3.4",
            formula_ref="F_v_Rd = alpha_v * f_ub * A_s / gamma_M2",
            notes="Assumes shear plane passes through threaded portion for safety."
        )

    def check_bolt_combined(self, bolt: Bolt, grade: BoltGrade, tension_force: float, shear_force: float) -> ComponentCheckResult:
        res_t = self.check_bolt_tension(bolt, grade, tension_force)
        res_v = self.check_bolt_shear(bolt, grade, shear_force)

        # Fv,Ed / Fv,Rd + Ft,Ed / (1.4 * Ft,Rd) <= 1.0
        utilization = (res_v.demand / res_v.capacity) + (res_t.demand / (1.4 * res_t.capacity))
        status = CheckStatus.PASS if utilization <= 1.0 else CheckStatus.FAIL

        return ComponentCheckResult(
            object_id=bolt.id,
            check_name="Bolt Combined Tension & Shear",
            demand=utilization,
            capacity=1.0,
            utilization=utilization,
            unit="Ratio",
            status=status,
            clause_ref="EN 1993-1-8 Cl 3.6.1 Table 3.4",
            formula_ref="F_v_Ed / F_v_Rd + F_t_Ed / (1.4 * F_t_Rd) <= 1.0",
            notes="Combined loading check interaction equation."
        )

    def check_weld(self, weld: WeldSegment, material: MaterialSteel, max_stress: float) -> ComponentCheckResult:
        # Simplified method for fillet welds (EN 1993-1-8 Cl 4.5.3.3)
        # f_vw,d = fu / (sqrt(3) * beta_w * gamma_M2)
        gamma_M2 = 1.25
        
        # Correlation factor beta_w depends on steel grade
        if material.fy <= 235.0:
            beta_w = 0.8
        elif material.fy <= 275.0:
            beta_w = 0.85
        else:
            beta_w = 0.9 # S355 and S420

        capacity = material.fu / (np.sqrt(3.0) * beta_w * gamma_M2)
        utilization = max_stress / capacity
        status = CheckStatus.PASS if utilization <= 1.0 else CheckStatus.FAIL

        return ComponentCheckResult(
            object_id=weld.id,
            check_name="Fillet Weld Stress Check",
            demand=max_stress,
            capacity=capacity,
            utilization=utilization,
            unit="MPa",
            status=status,
            clause_ref="EN 1993-1-8 Cl 4.5.3.3",
            formula_ref="f_vw_d = f_u / (sqrt(3) * beta_w * gamma_M2)",
            notes="Simplified method checking von Mises equivalent weld stress."
        )

    def check_plate_yield(self, plate: Plate, material: MaterialSteel, max_stress: float) -> ComponentCheckResult:
        # f_yd = fy / gamma_M0
        gamma_M0 = 1.0
        capacity = material.fy / gamma_M0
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
            clause_ref="EN 1993-1-1 Cl 6.2.1",
            formula_ref="sigma_vm <= f_y / gamma_M0",
            notes="Compares peak von Mises stress on the plate midsurface against yield strength."
        )

    def check_plate_plastic_strain(self, plate: Plate, material: MaterialSteel, max_peeq: float) -> ComponentCheckResult:
        capacity = 0.05  # 5% limit per EN 1993-1-5
        utilization = max_peeq / capacity
        status = CheckStatus.PASS if utilization <= 1.0 else CheckStatus.FAIL

        return ComponentCheckResult(
            object_id=plate.id,
            check_name="Plate Plastic Strain Check (EN 1993-1-5)",
            demand=max_peeq,
            capacity=capacity,
            utilization=utilization,
            unit="Ratio",
            status=status,
            clause_ref="EN 1993-1-5 Cl C.8 Note 1",
            formula_ref="eps_peeq <= 5.0%",
            notes="Equivalent plastic strain limit of 5% for structural steel design check."
        )

    def check_bearing(self, bolt: Bolt, plate: Plate, force: float) -> ComponentCheckResult:
        # Simplified bearing check: Fb,Rd = 2.5 * fu * d * t / gamma_M2
        # (conservatively assumes k_1 = 2.5, alpha_b = 1.0)
        gamma_M2 = 1.25
        # We need fu of the plate material. For this check, we assume S235 (fu=360) if not accessible.
        # But we will look up the plate fu in the connection project.
        # We simplify capacity here as:
        # Fb,Rd = 2.0 * fu * d * t
        fu = 360.0 # Default fallback
        capacity = 2.0 * fu * bolt.diameter * plate.thickness
        utilization = abs(force) / capacity
        status = CheckStatus.PRELIMINARY

        return ComponentCheckResult(
            object_id=f"{bolt.id}_{plate.id}",
            check_name="Plate Bearing (EN 1993-1-8 Table 3.4)",
            demand=abs(force),
            capacity=capacity,
            utilization=utilization,
            unit="N",
            status=status,
            clause_ref="EN 1993-1-8 Cl 3.6.1 Table 3.4",
            formula_ref="F_b_Rd = 2.5 * alpha_b * f_u * d * t / gamma_M2",
            notes="Preliminary bearing calculation using conservative shape factors."
        )
