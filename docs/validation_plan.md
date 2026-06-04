# SteelJoint CBFEM Pro — Verification & Validation Plan

This document details the strategies, patch tests, and guidelines used to verify and validate the mathematical models, finite element solver, and code checking equations in SteelJoint CBFEM Pro.

## 1. Philosophy of Verification and Validation
- **Verification**: Are we solving the equations correctly? (Checking code correctness, convergence tests, singular stiffness matrix detections, unit checks).
- **Validation**: Are we solving the right equations? (Comparing results against analytical calculations, published standards benchmarks, and third-party software).

## 2. Unit Testing Strategy
Every critical function is unit tested.
- Conversion checks on standard SI dimensions.
- Boundary condition alignment checks.
- Material property range validations.

## 3. FEM Patch Tests
- **Uniaxial Tension**: A single rectangular plate modeled with Constant Strain Triangles (CST/T3) under uniform tension. The computed stress $\sigma_x$ must exactly match the analytical $P / A$ value.
- **Pure Shear**: A rectangular plate under uniform boundary shear. The computed shear stress $\tau_{xy}$ must match analytical expectations.

## 4. Benchmark Verification Cases
Each calculation benchmark case is stored in `tests/regression/` and compared with:
- **Hand Calculations**: Euler-Bernoulli beam theory and standard mechanical formulas for bolt/weld stress.
- **Standard Guidelines**: Eurocode 3 EN 1993-1-8 design table validation cases and AISC 360-16 structural connection example designs.

## 5. Engineering Review Checklist & Release Gate
Before any software version is tagged for production use:
1. All regression test suites must pass within a 1% tolerance window.
2. The singular-matrix diagnostics must identify all rigid body modes.
3. Every report generated must display the mandatory engineering disclaimer.
