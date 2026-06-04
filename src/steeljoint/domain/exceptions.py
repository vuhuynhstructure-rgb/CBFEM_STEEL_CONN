class SteelJointError(Exception):
    """Base exception for SteelJoint CBFEM Pro."""
    pass

class GeometryError(SteelJointError):
    """Raised when geometry validation or operation fails."""
    pass

class MeshError(SteelJointError):
    """Raised when meshing fails or mesh quality is invalid."""
    pass

class SolverError(SteelJointError):
    """Raised when structural FEM solver fails to assemble or solve."""
    pass

class DesignCheckError(SteelJointError):
    """Raised when code standard design check encounters issues."""
    pass

class UnitError(SteelJointError):
    """Raised when unit system mismatch or invalid unit is specified."""
    pass

class ProjectIOError(SteelJointError):
    """Raised when reading, writing, or migrating project files fails."""
    pass
