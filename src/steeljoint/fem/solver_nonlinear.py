import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from typing import List, Dict, Any, Tuple
from pydantic import BaseModel, Field
from steeljoint.domain.result import SolverDiagnostics, AnalysisStatus
from steeljoint.cbfem.model_builder import AnalysisModel
from steeljoint.fem.assembler import FEMAssembler

class NonlinearAnalysisSettings(BaseModel):
    max_steps: int = Field(10, description="Number of load increments")
    max_iterations: int = Field(25, description="Max NR iterations per step")
    tolerance_force: float = Field(1e-3, description="Force residual tolerance")
    tolerance_displacement: float = Field(1e-3, description="Displacement increment tolerance")

class NonlinearSolverResult:
    def __init__(
        self,
        status: AnalysisStatus,
        message: str,
        steps_completed: int,
        converged: bool,
        convergence_history: List[Dict[str, float]] = None,
        U: np.ndarray = None,
        R: np.ndarray = None
    ):
        self.status = status
        self.message = message
        self.steps_completed = steps_completed
        self.converged = converged
        self.convergence_history = convergence_history if convergence_history is not None else []
        self.U = U if U is not None else np.zeros(0)
        self.R = R if R is not None else np.zeros(0)


class NonlinearStaticSolver:
    """Newton-Raphson incremental-iterative solver for elasto-plastic and contact analysis."""

    @staticmethod
    def solve_nonlinear(
        model: AnalysisModel,
        settings: NonlinearAnalysisSettings = NonlinearAnalysisSettings()
    ) -> NonlinearSolverResult:
        """
        Solves the nonlinear system K(U)*U = F using Newton-Raphson load-stepping.
        """
        num_nodes = len(model.nodes)
        num_dofs = 6 * num_nodes

        # 1. Identify fixed and free DOFs
        fixed_dofs = set()
        for bc in model.boundary_conditions:
            base_idx = 6 * bc.node_id
            bc_fixed = bc.fixed_dofs
            if len(bc_fixed) < 6:
                bc_fixed = bc_fixed + [True] * (6 - len(bc_fixed))
            for d in range(6):
                if bc_fixed[d]:
                    fixed_dofs.add(base_idx + d)

        all_dofs = set(range(num_dofs))
        free_dofs = sorted(list(all_dofs - fixed_dofs))
        fixed_dofs = sorted(list(fixed_dofs))

        if not free_dofs:
            return NonlinearSolverResult(
                status=AnalysisStatus.SOLVED,
                message="All DOFs fixed.",
                steps_completed=settings.max_steps,
                converged=True,
                U=np.zeros(num_dofs),
                R=np.zeros(num_dofs)
            )

        # 2. Assemble external load vector
        F_ext_full = np.zeros(num_dofs)
        for load in model.loads:
            base_idx = 6 * load.node_id
            if base_idx + 5 < num_dofs:
                F_ext_full[base_idx] += load.fx
                F_ext_full[base_idx + 1] += load.fy
                F_ext_full[base_idx + 2] += load.fz
                F_ext_full[base_idx + 3] += getattr(load, 'mx', 0.0)
                F_ext_full[base_idx + 4] += getattr(load, 'my', 0.0)
                F_ext_full[base_idx + 5] += getattr(load, 'mz', 0.0)

        # 3. Initialize displacement and state variables
        U = np.zeros(num_dofs)
        U_n = np.zeros(num_dofs)
        history = []
        converged_all = True

        # Initialize element plasticity history states
        for elem in model.elements:
            elem.stress = np.zeros(3)
            elem.peeq = 0.0
            elem.stress_n = np.zeros(3)
            elem.peeq_n = 0.0
            elem.D_ep = elem.D_elastic.copy()

        # Incremental Load Stepping
        for step in range(1, settings.max_steps + 1):
            factor = step / settings.max_steps
            F_step = factor * F_ext_full

            # Newton-Raphson iterations
            for iteration in range(1, settings.max_iterations + 1):
                # Update element plasticity states based on current U
                for elem in model.elements:
                    elem.update_plasticity_state(U, U_n)

                # Update springs internal elongation states based on current U
                for spring in model.springs:
                    delta = spring.update_state(U)
                    
                    # Update spring active status and tangent properties
                    s_type = getattr(spring, 'spring_type', 'weld')
                    f_tension_max = getattr(spring, 'f_tension_max', 1e9)
                    
                    if s_type == 'contact':
                        if delta <= 0.0:
                            spring.active = True
                        else:
                            spring.active = False
                    elif s_type == 'bolt':
                        if delta >= 0.0:
                            # In tension
                            spring.active = True
                            # Yielding check
                            delta_y = f_tension_max / max(1e-3, spring.k_axial)
                            if delta > delta_y:
                                # Yielded / plastic state: reduce tangent axial stiffness
                                spring.k_axial_tangent = 1e-4 * spring.k_axial
                            else:
                                spring.k_axial_tangent = spring.k_axial
                        else:
                            # In compression / clearance
                            spring.active = False

                # Assemble tangent stiffness matrix K_tan
                # Assemble list of active elements
                row_indices = []
                col_indices = []
                matrix_data = []

                # Add shell elements (constant stiffness)
                for elem in model.elements:
                    k_elem = elem.compute_stiffness()
                    dofs = elem.get_node_dofs()
                    for i in range(18):
                        for j in range(18):
                            row_indices.append(dofs[i])
                            col_indices.append(dofs[j])
                            matrix_data.append(k_elem[i, j])

                # Add spring elements (tangent stiffness)
                for spring in model.springs:
                    # Temporarily backup axial stiffness and swap with tangent if yielded
                    orig_k_axial = spring.k_axial
                    if getattr(spring, 'spring_type', 'weld') == 'bolt' and spring.active:
                        spring.k_axial = getattr(spring, 'k_axial_tangent', orig_k_axial)

                    k_elem = spring.compute_stiffness()
                    
                    # Restore original k_axial
                    spring.k_axial = orig_k_axial

                    dofs = spring.get_node_dofs()
                    for i in range(12):
                        for j in range(12):
                            row_indices.append(dofs[i])
                            col_indices.append(dofs[j])
                            matrix_data.append(k_elem[i, j])

                K_tan = sp.coo_matrix((matrix_data, (row_indices, col_indices)), shape=(num_dofs, num_dofs)).tocsr()

                # Compute Internal Forces F_int
                F_int = np.zeros(num_dofs)
                # Shell element internal force from stress and bending
                for elem in model.elements:
                    dofs = elem.get_node_dofs()
                    u_elem = U[dofs]
                    F_int[dofs] += elem.compute_internal_force(u_elem)

                # Spring element internal force based on current axial and shear displacements
                for spring in model.springs:
                    dofs = spring.get_node_dofs()
                    U_elem = U[dofs]
                    
                    # Local spring coordinates transformation
                    p1 = spring.node_coords[0]
                    p2 = spring.node_coords[1]
                    v_axis = p2 - p1
                    length = np.linalg.norm(v_axis)
                    if length < 1e-6:
                        ux = np.array([1.0, 0.0, 0.0])
                    else:
                        ux = v_axis / length

                    if abs(ux[0]) < 0.9:
                        ref = np.array([1.0, 0.0, 0.0])
                    else:
                        ref = np.array([0.0, 1.0, 0.0])
                    
                    uy = np.cross(ux, ref)
                    uy = uy / np.linalg.norm(uy)
                    uz = np.cross(ux, uy)
                    R_rot = np.column_stack((ux, uy, uz))

                    T_spring = np.zeros((12, 12))
                    for i in range(4):
                        T_spring[3*i : 3*i+3, 3*i : 3*i+3] = R_rot.T

                    u_loc_3d = T_spring @ U_elem
                    
                    # Local relative translation displacements between node 2 and node 1
                    du_loc_x = u_loc_3d[6] - u_loc_3d[0] # elongation
                    du_loc_y = u_loc_3d[7] - u_loc_3d[1] # shear y
                    du_loc_z = u_loc_3d[8] - u_loc_3d[2] # shear z

                    s_type = getattr(spring, 'spring_type', 'weld')
                    f_tension_max = getattr(spring, 'f_tension_max', 1e9)

                    # Compute axial and shear forces
                    F_a = 0.0
                    F_sy = 0.0
                    F_sz = 0.0

                    if s_type == 'contact':
                        if du_loc_x <= 0.0:  # In compression
                            F_a = spring.k_axial * du_loc_x
                            F_sy = spring.k_shear * du_loc_y
                            F_sz = spring.k_shear * du_loc_z
                    elif s_type == 'bolt':
                        if du_loc_x >= 0.0:  # In tension
                            delta_y = f_tension_max / max(1e-3, spring.k_axial)
                            if du_loc_x > delta_y:
                                # Capped force at yield with tiny hardening
                                F_a = f_tension_max + 1e-4 * spring.k_axial * (du_loc_x - delta_y)
                            else:
                                F_a = spring.k_axial * du_loc_x
                            F_sy = spring.k_shear * du_loc_y
                            F_sz = spring.k_shear * du_loc_z
                    else: # weld / bilateral elastic
                        F_a = spring.k_axial * du_loc_x
                        F_sy = spring.k_shear * du_loc_y
                        F_sz = spring.k_shear * du_loc_z

                    # Local internal force vector
                    f_int_loc = np.array([-F_a, -F_sy, -F_sz, 0, 0, 0, F_a, F_sy, F_sz, 0, 0, 0])
                    # Rotate back to global
                    F_int_glob = T_spring.T @ f_int_loc
                    F_int[dofs] += F_int_glob

                # Compute Residual Force vector R
                R = F_step - F_int

                # Solve correction equation K_tan * dU = R
                K_ff = K_tan[free_dofs, :][:, free_dofs]
                R_f = R[free_dofs]

                # Check singular matrix
                diagonal = K_ff.diagonal()
                if np.any(np.abs(diagonal) < 1e-9):
                    return NonlinearSolverResult(
                        status=AnalysisStatus.SINGULAR,
                        message="Solver encountered a singular tangent matrix during Newton-Raphson iteration.",
                        steps_completed=step - 1,
                        converged=False,
                        U=U,
                        R=np.zeros(num_dofs)
                    )

                try:
                    dU_f = spla.spsolve(K_ff, R_f)
                except Exception as e:
                    return NonlinearSolverResult(
                        status=AnalysisStatus.SINGULAR,
                        message=f"Tangent stiffness matrix solve failed: {str(e)}",
                        steps_completed=step - 1,
                        converged=False,
                        U=U,
                        R=np.zeros(num_dofs)
                    )

                # Reconstruct full dU
                dU = np.zeros(num_dofs)
                dU[free_dofs] = dU_f

                # Update displacements
                U += dU

                # Check convergence
                res_norm = np.linalg.norm(R_f)
                ext_norm = np.linalg.norm(F_step[free_dofs])
                rel_res = res_norm / max(1.0, ext_norm)
                
                disp_norm = np.linalg.norm(dU_f)
                u_norm = np.linalg.norm(U[free_dofs])
                rel_disp = disp_norm / max(1.0, u_norm)

                history.append({
                    "step": step,
                    "factor": factor,
                    "iteration": iteration,
                    "force_residual": float(rel_res),
                    "displacement_increment": float(rel_disp)
                })

                if rel_res < settings.tolerance_force and rel_disp < settings.tolerance_displacement:
                    # Save converged state for next step
                    U_n = U.copy()
                    for elem in model.elements:
                        elem.stress_n = elem.stress.copy()
                        elem.peeq_n = elem.peeq
                    break
            else:
                converged_all = False
                break

        # Compute reactions R_react = K_tan * U - F_ext
        R_react = K_tan @ U - F_ext_full

        if converged_all:
            return NonlinearSolverResult(
                status=AnalysisStatus.SOLVED,
                message="Nonlinear solve converged successfully.",
                steps_completed=settings.max_steps,
                converged=True,
                convergence_history=history,
                U=U,
                R=R_react
            )
        else:
            return NonlinearSolverResult(
                status=AnalysisStatus.UNCONVERGED,
                message="Nonlinear solver exceeded maximum iterations without converging.",
                steps_completed=settings.max_steps,
                converged=False,
                convergence_history=history,
                U=U,
                R=R_react
            )
