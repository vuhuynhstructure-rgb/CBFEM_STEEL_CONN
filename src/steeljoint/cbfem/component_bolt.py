from typing import Tuple
import numpy as np
from steeljoint.domain.bolts import Bolt
from steeljoint.domain.materials import BoltGrade

class BoltComponent:
    """Computes stiffness and strength properties of bolt components."""

    @staticmethod
    def get_tensile_area(diameter: float) -> float:
        """Returns the thread tensile stress area of standard metric bolts (approximate)."""
        # Standard metric bolt pitch values can be approximated: As = pi/4 * (d - 0.9382 * p)^2
        # A conservative structural design factor is 0.78 * gross area
        gross_area = np.pi * diameter**2 / 4.0
        return 0.78 * gross_area

    @staticmethod
    def compute_stiffnesses(
        bolt: Bolt, 
        grade: BoltGrade, 
        grip_length: float
    ) -> Tuple[float, float]:
        """
        Computes tension and shear stiffnesses for a bolt.
        Returns:
            k_axial: axial stiffness in N/mm
            k_shear: shear stiffness in N/mm
        """
        As = BoltComponent.get_tensile_area(bolt.diameter)
        E = 210000.0  # Bolt steel elastic modulus
        
        # Grip length must be positive
        g_len = max(2.0, grip_length)

        # Axial stiffness: K = E * As / L
        k_axial = E * As / g_len

        # Shear stiffness: standard CBFEM bolt shear stiffness is approx 0.5 * axial stiffness
        k_shear = 0.5 * k_axial

        return k_axial, k_shear
