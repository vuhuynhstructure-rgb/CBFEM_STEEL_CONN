# SteelJoint CBFEM Pro — Software Architecture

This document describes the software design and pipelines of the SteelJoint CBFEM Pro system.

## 1. Overall System Architecture

The software is organized under a modular design following the Domain-Driven Design (DDD) principles:

```mermaid
graph TD
    Domain[Domain Models & Units] --> Geometry[Geometry & Coord System]
    Geometry --> Meshing[Meshing Pipeline]
    Meshing --> FEM[FEM Solver Assembly]
    FEM --> CBFEM[CBFEM Model Builder]
    CBFEM --> Standards[Design Standard Checks]
    Standards --> Reporting[Jinja2 / PDF Reporting]
    Standards --> UI[PySide6 UI App]
    UI --> IO[Project JSON Import/Export]
```

- **Domain**: Holds Pydantic validation models representing standard structural entities (steel grades, bolts, welds, plates). Handles UnitSystem translation.
- **Geometry**: Computes 3D points, projections, intersection points, and polygon validation.
- **Meshing**: Generates triangular mesh for midsurfaces of plates. Includes refinement zones for holes and welds.
- **FEM**: Linear-static solver, element stiffness matrices (CST T3), boundary conditions, and post-processor.
- **CBFEM Builder**: Connects separate plates using line and link connector springs.
- **Standards**: Standard-specific checks (AISC, Eurocode) calculating capacities and utilizing results.
- **Reporting**: Report templates & compilers generating standard calculation sheets.
- **UI**: Desktop application for graphical entry, validation, execution, and plotting.

## 2. Core Execution Pipeline

The core analytical pipeline proceeds as follows:

```mermaid
sequenceDiagram
    participant UI as User Interface / CLI
    participant Builder as CBFEM Model Builder
    participant Mesh as Mesher
    participant Solver as FEM Solver
    participant Standards as Standard Checks
    participant Rep as Report Generator

    UI->>Builder: Pass ConnectionProject
    Builder->>Mesh: Generate plate meshes
    Mesh-->>Builder: Return Nodes and Elements
    Builder->>Solver: Build Global Stiffness Matrix & Solve
    Solver-->>Builder: Return Displacements and Stresses
    Builder->>Standards: Perform Component checks
    Standards-->>UI: Return DesignSummary (PASS/FAIL)
    UI->>Rep: Export Report
```

## 3. Component-Based Finite Element Method (CBFEM) representation
- **Plates**: Modeled as 2D plane stress triangular shell elements (Constant Strain Triangles) at the mid-surface.
- **Bolts**: Modeled as non-linear spring links in tension (uniaxial with limit capacity) and shear.
- **Welds**: Modeled as a distributed set of shear/tension springs linking elements along the weld line.
- **Contact**: Modeled as compression-only springs between touching surfaces.
