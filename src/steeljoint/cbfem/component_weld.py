from typing import Tuple

class WeldComponent:
    """Computes stiffness properties of fillet welds."""

    @staticmethod
    def compute_stiffnesses(
        throat_thickness: float, 
        tributary_length: float
    ) -> Tuple[float, float]:
        """
        Computes tension and shear stiffnesses for a weld segment of a given length.
        Returns:
            k_axial: normal direction stiffness in N/mm
            k_shear: shear direction stiffness in N/mm
        """
        E = 210000.0  # Steel Young's Modulus
        G = E / (2.0 * (1.0 + 0.3)) # Shear modulus (~80,769 MPa)
        
        # Effective weld thickness / spring deformation length (typically 1.0 - 2.0 mm)
        weld_deformation_length = 2.0 

        # Stiffness = E * A / L = E * (a * L_trib) / L_def
        k_axial = E * (throat_thickness * tributary_length) / weld_deformation_length
        k_shear = G * (throat_thickness * tributary_length) / weld_deformation_length

        return k_axial, k_shear
