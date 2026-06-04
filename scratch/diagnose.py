import sys
import numpy as np
from steeljoint.meshing.mesh_model import MeshNode
from steeljoint.fem.spring import SpringElement3D
from steeljoint.fem.loads import NodalLoad
from steeljoint.fem.boundary_conditions import BoundaryCondition
from steeljoint.cbfem.model_builder import AnalysisModel
from steeljoint.fem.solver_nonlinear import NonlinearStaticSolver, NonlinearAnalysisSettings

def diagnose_contact():
    model = AnalysisModel()
    model.nodes = [
        MeshNode(id=0, x=0.0, y=0.0, z=0.0),
        MeshNode(id=1, x=10.0, y=0.0, z=0.0)
    ]
    spring = SpringElement3D(
        id=0,
        node_ids=[0, 1],
        node_coords=[model.nodes[0].to_array(), model.nodes[1].to_array()],
        k_axial=10000.0,
        k_shear=0.0
    )
    spring.spring_type = "contact"
    model.springs.append(spring)
    model.boundary_conditions.append(
        BoundaryCondition(node_id=0, fixed_dofs=[True, True, True, True, True, True])
    )
    model.boundary_conditions.append(
        BoundaryCondition(node_id=1, fixed_dofs=[False, True, True, True, True, True])
    )

    model.loads = [NodalLoad(node_id=1, fx=-5000.0)]
    settings = NonlinearAnalysisSettings(max_steps=5, max_iterations=10)
    
    print("--- Running diagnose_contact ---")
    result = NonlinearStaticSolver.solve_nonlinear(model, settings)
    print(f"Converged: {result.converged}")
    print(f"Status: {result.status}")
    print(f"Message: {result.message}")
    print(f"Displacement (Node 1 UX): {result.U[6 * 1] if len(result.U) > 6 else 'N/A'}")
    print("Convergence History:")
    for h in result.convergence_history:
        print(f"  Step {h['step']}, Iter {h['iteration']}: Residual Norm = {h['force_residual']:.6e}, Disp Norm = {h['displacement_increment']:.6e}")

if __name__ == '__main__':
    diagnose_contact()
