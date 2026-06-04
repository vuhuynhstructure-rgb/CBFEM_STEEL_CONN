from steeljoint.domain.exceptions import ProjectIOError

class IFCExporterStub:
    """Export interface placeholder for IFC BIM models (Phase 2 feature)."""

    @staticmethod
    def export_ifc_model(filepath: str) -> None:
        raise ProjectIOError("IFC export is not implemented in this MVP release (Phase 2 feature).")
