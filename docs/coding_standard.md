# Coding Standards and Verification guidelines

1. Use Python 3.11+ type hints.
2. Custom exceptions should be raised for domain validation and solver errors:
   - `GeometryError`
   - `MeshError`
   - `SolverError`
   - `DesignCheckError`
   - `UnitError`
   - `ProjectIOError`
3. Always validate quantities are non-negative and finite.
