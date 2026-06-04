import os
import sys
import argparse
import json

import numpy as np
from steeljoint.io.project_io import ProjectIO
from steeljoint.cbfem.model_builder import CBFEMBuilder
from steeljoint.qa.diagnostics import ConnectionDiagnostics
from steeljoint.fem.assembler import FEMAssembler
from steeljoint.fem.solver_nonlinear import NonlinearStaticSolver, NonlinearAnalysisSettings
from steeljoint.fem.postprocess import FEMPostProcessor
from steeljoint.cbfem.checks import CBFEMCheckRunner
from steeljoint.cbfem.design_summary import DesignSummaryAggregator
from steeljoint.reporting.pdf_report import ReportCompiler

def main() -> None:
    parser = argparse.ArgumentParser(
        description="SteelJoint CBFEM Pro - Automated Structural Connection Solver CLI"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Analyze sub-command
    analyze_parser = subparsers.add_parser("analyze", help="Analyze a connection project JSON file")
    analyze_parser.add_argument("input_file", help="Path to project JSON database file")
    analyze_parser.add_argument(
        "--out", default="results", help="Output directory for results and report (default: results/)"
    )

    args = parser.parse_args()

    if args.command == "analyze":
        run_analyze(args.input_file, args.out)

def run_analyze(input_file: str, out_dir: str) -> None:
    print(f"Loading project file: {input_file}...")
    if not os.path.exists(input_file):
        print(f"ERROR: Input file '{input_file}' does not exist.")
        sys.exit(1)

    try:
        project, warnings = ProjectIO.load_project(input_file)
        for w in warnings:
            print(f"Warning: {w}")
    except Exception as e:
        print(f"ERROR: Failed to load project database:\n{str(e)}")
        sys.exit(1)

    print(f"Successfully loaded connection: {project.name}")

    # Build model
    print("Generating structural meshing and boundary links...")
    try:
        model = CBFEMBuilder.build_analysis_model(project)
    except Exception as e:
        print(f"ERROR: Failed to build analysis mesh model: {str(e)}")
        sys.exit(1)

    # Diagnostics check
    is_valid, msgs = ConnectionDiagnostics.run_preanalysis_checks(model)
    for m in msgs:
        print(m)

    if not is_valid:
        print("ERROR: Connection model failed pre-analysis topology validation check.")
        sys.exit(1)

    # Solve
    print("Running nonlinear static solver (Newton-Raphson contact + bolt yielding)...")
    from steeljoint.domain.result import SolverDiagnostics, AnalysisStatus
    
    settings = NonlinearAnalysisSettings(max_steps=5, max_iterations=15)
    res_nl = NonlinearStaticSolver.solve_nonlinear(model, settings)
    
    # Print convergence history
    for entry in res_nl.convergence_history:
        print(f"  Step {entry['step']} ({entry['factor']*100.0:.0f}%), Iter {entry['iteration']}: Residual = {entry['force_residual']:.4e}, Disp = {entry['displacement_increment']:.4e}")
        
    if not res_nl.converged:
        print(f"ERROR: Nonlinear solver did not converge: {res_nl.message}")
        sys.exit(1)
        
    U = res_nl.U
    R = res_nl.R
    diag = SolverDiagnostics(
        status=res_nl.status,
        message=res_nl.message,
        residual_norm=0.0,
        max_displacement=float(np.max(np.abs(U))) if len(U) > 0 else 0.0,
        warnings=[]
    )
    
    print(f"Solver solved. Max Deflection: {diag.max_displacement:.3f} mm")

    # Postprocess stresses
    stresses = FEMPostProcessor.compute_element_stresses(model, model.elements, U)

    # Standard design checks
    print(f"Performing connection capacity checks under code standard: {project.design_code}...")
    check_results = CBFEMCheckRunner.run_checks(project, model, U, stresses)

    # Compile Design summary
    summary = DesignSummaryAggregator.aggregate(check_results, diag)
    print(f"Global Check Status: {summary.overall_status}")
    print(f"Critical governing utilization ratio: {summary.governing_utilization * 100.0:.1f}%")
    print(f"Controlling limit state check: {summary.governing_check}")
    print(f"Audit Provenance ID: {summary.provenance_id}")

    # Ensure output directory exists
    os.makedirs(out_dir, exist_ok=True)

    # 1. Save results database JSON file
    results_path = os.path.join(out_dir, "results.json")
    try:
        # Convert NumPy arrays to list for JSON serialization
        results_envelope = {
            "provenance_id": summary.provenance_id,
            "overall_status": summary.overall_status,
            "governing_utilization": summary.governing_utilization,
            "displacements": U.tolist(),
            "reactions": R.tolist(),
            "checks": [cr.model_dump() for cr in check_results]
        }
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(results_envelope, f, indent=4)
        print(f"Analysis results database exported to: {results_path}")
    except Exception as e:
        print(f"WARNING: Failed to write results JSON database: {str(e)}")

    # 2. Export design calculation report PDF/HTML
    report_pdf_path = os.path.join(out_dir, "report.pdf")
    try:
        res_report_path = ReportCompiler.generate_report(project, summary, report_pdf_path)
        print(f"Verification calculation sheet written to: {res_report_path}")
    except Exception as e:
        print(f"WARNING: Failed to compile design report file: {str(e)}")

    # Exit code based on check status
    if summary.overall_status == "FAIL":
        print("RESULT: CONNECTION FAILED CODE CHECK CAPACITY CHECKS.")
        sys.exit(2)
    else:
        print("RESULT: CONNECTION DESIGN PASSED.")
        sys.exit(0)

if __name__ == "__main__":
    main()
