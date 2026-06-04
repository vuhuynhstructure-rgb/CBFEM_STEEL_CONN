class PlateComponent:
    """Evaluates material yielding indices for steel plates."""

    @staticmethod
    def check_yielding(
        von_mises_stress: float, 
        fy: float
    ) -> float:
        """
        Calculates the plastic/yielding index.
        Utilization = von_mises / fy
        """
        return von_mises_stress / max(1.0, fy)
