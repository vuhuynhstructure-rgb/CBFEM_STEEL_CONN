"""
SteelJoint CBFEM Pro - Complete End-to-End API Example Run
-----------------------------------------------------------
This script programmatically builds a shear connection connection project,
runs geometry validation, meshes the components, solves the finite element system,
performs Eurocode 3 structural checks, and exports reports.
"""

import os
import json
import numpy as np

# Import domain components
from steeljoint.domain.project import ConnectionProject
from steeljoint.domain.materials import MaterialSteel, BoltGrade
from steeljoint.domain.bolts import Bolt
from steeljoint.domain.plates import Plate
from steeljoint.domain.welds import WeldSegment
from steeljoint.domain.connection import Member
from steeljoint.domain.loads import LoadCase, LoadCombination, MemberLoad
from steeljoint.geometry.kernel import Point2D, Point3D, Vector3D, LocalCoordinateSystem

# Import numerical CBFEM & solver components
from steeljoint.cbfem.model_builder import CBFEMBuilder
from steeljoint.qa.diagnostics import ConnectionDiagnostics
from steeljoint.fem.assembler import FEMAssembler
from steeljoint.fem.solver_nonlinear import NonlinearStaticSolver, NonlinearAnalysisSettings
from steeljoint.fem.postprocess import FEMPostProcessor
from steeljoint.cbfem.checks import CBFEMCheckRunner
from steeljoint.cbfem.design_summary import DesignSummaryAggregator
from steeljoint.reporting.pdf_report import ReportCompiler

def main():
    print("=====================================================================")
    print(" SteelJoint CBFEM Pro - Programmatic API Demonstration & Example Run")
    print("=====================================================================")

    # 1. Initialize a Connection Project
    project = ConnectionProject(
        id="example_shear_connection",
        name="Programmatic Bolted Fin-Plate Connection Demo",
        design_code="EN1993-1-8"
    )

    # 2. Add structural materials and grades
    steel_S275 = MaterialSteel(
        id="S275",
        name="Steel S275 JR",
        fy=275.0,  # Yield stress 275 MPa
        fu=430.0,  # Ultimate stress 430 MPa
        E=210000.0,  # Young's modulus (MPa)
        nu=0.3       # Poisson's ratio
    )
    project.materials.append(steel_S275)

    bolt_8_8 = BoltGrade(
        id="8.8",
        name="Grade 8.8 structural bolt",
        fyb=640.0,  # Yield strength 640 MPa
        fub=800.0   # Ultimate tensile strength 800 MPa
    )
    project.bolt_grades.append(bolt_8_8)

    # 3. Define Plates in local 2D vertices
    # PL_support (fin-plate welded to column): 80mm width x 150mm height, 10mm thick
    # Origin at global (0, 0, 0), normal X (aligned in Y-Z global plane)
    support_vertices = [
        Point2D(x=0.0, y=0.0),
        Point2D(x=80.0, y=0.0),
        Point2D(x=80.0, y=150.0),
        Point2D(x=0.0, y=150.0)
    ]
    pl_support = Plate(
        id="PL_support",
        thickness=10.0,
        material_id="S275",
        vertices_2d=support_vertices,
        lcs=LocalCoordinateSystem(
            origin=Point3D(x=0.0, y=0.0, z=0.0),
            axis_x=Vector3D(x=0.0, y=1.0, z=0.0),   # local x is global Y
            axis_y=Vector3D(x=0.0, y=0.0, z=1.0),   # local y is global Z
            axis_z=Vector3D(x=1.0, y=0.0, z=0.0)    # local z is global X (plate normal)
        )
    )
    project.plates.append(pl_support)

    # PL_loaded (connecting plate): 80mm width x 150mm height, 10mm thick
    # Placed at global X=10.0 (offset by 10mm), parallel to PL_support
    loaded_vertices = [
        Point2D(x=0.0, y=0.0),
        Point2D(x=80.0, y=0.0),
        Point2D(x=80.0, y=150.0),
        Point2D(x=0.0, y=150.0)
    ]
    pl_loaded = Plate(
        id="PL_loaded",
        thickness=10.0,
        material_id="S275",
        vertices_2d=loaded_vertices,
        lcs=LocalCoordinateSystem(
            origin=Point3D(x=10.0, y=0.0, z=0.0),  # Offset by 10mm
            axis_x=Vector3D(x=0.0, y=1.0, z=0.0),
            axis_y=Vector3D(x=0.0, y=0.0, z=1.0),
            axis_z=Vector3D(x=1.0, y=0.0, z=0.0)
        )
    )
    project.plates.append(pl_loaded)

    # 4. Define connection Bolts
    # Bolt 1: Diameter 16mm, Grade 8.8, global (5.0, 40.0, 40.0)
    bolt1 = Bolt(
        id="B1",
        diameter=16.0,
        grade_id="8.8",
        hole_type="Standard",
        pretension_flag=False,
        position=Point3D(x=5.0, y=40.0, z=40.0),
        connected_plates=["PL_support", "PL_loaded"]
    )
    # Bolt 2: Diameter 16mm, Grade 8.8, global (5.0, 40.0, 110.0)
    bolt2 = Bolt(
        id="B2",
        diameter=16.0,
        grade_id="8.8",
        hole_type="Standard",
        pretension_flag=False,
        position=Point3D(x=5.0, y=40.0, z=110.0),
        connected_plates=["PL_support", "PL_loaded"]
    )
    project.bolts.extend([bolt1, bolt2])

    # 5. Define connection Welds
    # Welds PL_support to column at edge local X=0 (global Y=0, Z range 0 to 150)
    weld1 = WeldSegment(
        id="W1",
        start=Point3D(x=0.0, y=0.0, z=0.0),
        end=Point3D(x=0.0, y=0.0, z=150.0),
        throat_thickness=6.0,
        connected_plates=["PL_support", "PL_loaded"] # simplified links
    )
    project.welds.append(weld1)

    # 6. Define members for boundaries and loading
    m_support = Member(
        id="M_support",
        name="Support Web",
        cross_section_id="IPE200",
        material_id="S275",
        lcs=LocalCoordinateSystem(
            origin=Point3D(x=0.0, y=0.0, z=0.0),
            axis_x=Vector3D(x=1.0, y=0.0, z=0.0),
            axis_y=Vector3D(x=0.0, y=1.0, z=0.0),
            axis_z=Vector3D(x=0.0, y=0.0, z=1.0)
        ),
        is_bearing=True
    )
    m_loaded = Member(
        id="M_loaded",
        name="Beam Web",
        cross_section_id="IPE200",
        material_id="S275",
        lcs=LocalCoordinateSystem(
            origin=Point3D(x=10.0, y=0.0, z=0.0),
            axis_x=Vector3D(x=1.0, y=0.0, z=0.0),
            axis_y=Vector3D(x=0.0, y=1.0, z=0.0),
            axis_z=Vector3D(x=0.0, y=0.0, z=1.0)
        ),
        is_bearing=False
    )
    project.members.extend([m_support, m_loaded])

    # 7. Apply Ultimate Limit State loads
    # Shear load Vz = -15 kN (applied to the loaded beam end)
    uls_shear = MemberLoad(
        member_id="M_loaded",
        N=0.0,
        Vy=0.0,
        Vz=-15000.0,  # 15 kN down
        Mx=0.0,
        My=0.0,
        Mz=0.0
    )
    load_case = LoadCase(
        id="LC1",
        name="ULS Load Case",
        member_loads=[uls_shear]
    )
    project.load_cases.append(load_case)

    # Load combination
    project.load_combinations.append(LoadCombination(
        id="CO1",
        name="1.35 * LC1",
        factors={"LC1": 1.35}
    ))

    # 8. Compile Finite Element Mesh & Boundary Links
    print("\n--- STEP 1: Building CBFEM Analysis Model & Triangulating Plates ---")
    model = CBFEMBuilder.build_analysis_model(project, mesh_size=15.0)
    print(f"  Nodes generated in global space: {len(model.nodes)}")
    print(f"  Constant Strain Triangle Elements: {len(model.elements)}")
    print(f"  Spring links (bolts/welds): {len(model.springs)}")

    # Pre-analysis diagnostics
    is_valid, diag_messages = ConnectionDiagnostics.run_preanalysis_checks(model)
    for msg in diag_messages:
        print(f"  Diagnostic: {msg}")
    if not is_valid:
        print("  ERROR: Topology validation failed.")
        return

    # 9. Stiffness Matrix Assembly & Solve
    print("\n--- STEP 2: Assembling Global Stiffness & Solving FE System ---")
    settings = NonlinearAnalysisSettings(max_steps=5, max_iterations=15)
    res_nl = NonlinearStaticSolver.solve_nonlinear(model, settings)
    
    if not res_nl.converged:
        print(f"  ERROR: Nonlinear solver did not converge: {res_nl.message}")
        return
        
    U = res_nl.U
    R = res_nl.R
    
    from steeljoint.domain.result import SolverDiagnostics
    solver_diag = SolverDiagnostics(
        status=res_nl.status,
        message=res_nl.message,
        residual_norm=0.0,
        max_displacement=float(np.max(np.abs(U))) if len(U) > 0 else 0.0,
        warnings=[]
    )

    print(f"  Solver Static Run: {solver_diag.status}")
    print(f"  Max Deflection in connection: {solver_diag.max_displacement:.4f} mm")

    # 10. Post-process stress fields
    stresses = FEMPostProcessor.compute_element_stresses(model, model.elements, U)
    all_vm_stresses = [val[3] for val in stresses.values()]
    print(f"  Maximum Plate von Mises Stress: {max(all_vm_stresses):.2f} MPa")

    # 11. Run Design Code checks (EN 1993-1-8)
    print("\n--- STEP 3: Performing Eurocode 3 Capacity Checks ---")
    check_results = CBFEMCheckRunner.run_checks(project, model, U, stresses)
    summary = DesignSummaryAggregator.aggregate(check_results, solver_diag)

    print(f"  Connection Integrity Status: {summary.overall_status}")
    print(f"  Governing Component Check: {summary.governing_check}")
    print(f"  Governing Capacity Utilization: {summary.governing_utilization * 100.0:.1f}%")
    print(f"  System Provenance Tracking ID: {summary.provenance_id}")

    # 12. Save Results and Compile Report
    print("\n--- STEP 4: Exporting Project Data & HTML Calculation Sheets ---")
    out_dir = "results_example"
    os.makedirs(out_dir, exist_ok=True)
    
    # Save project to JSON
    json_path = os.path.join(out_dir, "example_project.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(project.model_dump(), f, indent=4)
    print(f"  Database JSON exported: {json_path}")

    # Export calculation sheet
    pdf_path = os.path.join(out_dir, "example_report.pdf")
    res_path = ReportCompiler.generate_report(project, summary, pdf_path)
    print(f"  Design verification sheet successfully written to: {res_path}")
    print("\n=====================================================================")
    print(" RUN COMPLETED SUCCESSFULLY.")
    print("=====================================================================")

if __name__ == "__main__":
    main()
