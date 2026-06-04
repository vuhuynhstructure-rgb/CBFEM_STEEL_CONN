from steeljoint.domain.exceptions import ProjectIOError

class DXFImporterStub:
    """Import interface placeholder for DXF geometric boundaries (Phase 2 feature)."""

    @staticmethod
    def import_dxf_profile(filepath: str) -> None:
        raise ProjectIOError("DXF import is not implemented in this MVP release (Phase 2 feature).")
