from typing import Tuple

class ContactComponent:
    """Computes stiffness properties of plate-to-plate contact regions."""

    @staticmethod
    def compute_stiffness(
        plate1_thickness: float,
        plate2_thickness: float,
        tributary_area: float
    ) -> float:
        """
        Computes the compression stiffness of the contact region.
        In linear analysis, this is modeled as a bilateral high-stiffness spring.
        """
        E = 210000.0  # Steel Young's Modulus
        eff_thickness = 0.5 * (plate1_thickness + plate2_thickness)
        
        # K = E * A / L
        stiffness = E * tributary_area / max(1.0, eff_thickness)
        return stiffness
