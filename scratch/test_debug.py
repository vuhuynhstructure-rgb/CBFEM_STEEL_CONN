import numpy as np
from steeljoint.io.project_io import ProjectIO
from steeljoint.cbfem.model_builder import CBFEMBuilder
from steeljoint.fem.solver_nonlinear import NonlinearStaticSolver, NonlinearAnalysisSettings
from steeljoint.cbfem.checks import CBFEMCheckRunner
from steeljoint.cbfem.design_summary import DesignSummaryAggregator

def test():
    input_file = "examples/base_plate_stub.json"
    print(f"Loading project from: {input_file}")
    project, _ = ProjectIO.load_project(input_file)
    
    print("Building CBFEM numerical model...")
    model = CBFEMBuilder.build_analysis_model(project)
    
    print("Solving nonlinear static system (Newton-Raphson)...")
    settings = NonlinearAnalysisSettings(max_steps=5, max_iterations=20)
    res_nl = NonlinearStaticSolver.solve_nonlinear(model, settings)
    
    print("Solver Finished.")
    print("Status:", res_nl.status)
    print("Converged:", res_nl.converged)
    print(f"Max Displacement: {np.max(np.abs(res_nl.U)):.4f} mm")
    
    # Check if solved successfully
    if res_nl.converged:
        from steeljoint.domain.result import SolverDiagnostics
        solver_diag = SolverDiagnostics(
            status=res_nl.status,
            message=res_nl.message,
            residual_norm=0.0,
            max_displacement=float(np.max(np.abs(res_nl.U))),
            warnings=[]
        )
        
        from steeljoint.fem.postprocess import FEMPostProcessor
        print("Recovering stresses...")
        stresses = FEMPostProcessor.compute_element_stresses(model, model.elements, res_nl.U)
        
        print("Running design code checks...")
        check_results = CBFEMCheckRunner.run_checks(project, model, res_nl.U, stresses)
        summary = DesignSummaryAggregator.aggregate(check_results, solver_diag)
        
        print("\n================== DESIGN CHECK SUMMARY ==================")
        print(f"Overall Status: {summary.overall_status}")
        print(f"Governing Check: {summary.governing_check}")
        print(f"Governing Ratio: {summary.governing_utilization * 100.0:.2f}%")
        print("----------------------------------------------------------")
        print("Component-level Results:")
        for res in check_results:
            print(f"  Component: {res.object_id}")
            print(f"    Check: {res.check_name}")
            print(f"    Demand: {res.demand:.2f} {res.unit}, Capacity: {res.capacity:.2f} {res.unit}")
            print(f"    Ratio: {res.utilization * 100.0:.2f}% | Status: {res.status}")
        print("==========================================================")

if __name__ == "__main__":
    test()
