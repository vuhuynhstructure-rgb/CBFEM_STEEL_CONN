import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from typing import List, Tuple, Dict
from steeljoint.domain.exceptions import SolverError
from steeljoint.meshing.mesh_model import Mesh
from steeljoint.fem.boundary_conditions import BoundaryCondition
from steeljoint.domain.result import SolverDiagnostics, AnalysisStatus

class LinearStaticSolver:
    """Solves global FE structural equation systems K * U = F under boundary conditions (6 DOFs/node)."""

    @staticmethod
    def solve(
        mesh: Mesh,
        K: sp.coo_matrix,
        F: np.ndarray,
        boundary_conditions: List[BoundaryCondition]
    ) -> Tuple[np.ndarray, np.ndarray, SolverDiagnostics]:
        """
        Solves the linear equation system K * U = F.
        Returns:
            U: displacement vector (size 6N)
            R: reaction force vector (size 6N)
            diagnostics: SolverDiagnostics detailing solve status
        """
        num_nodes = len(mesh.nodes)
        num_dofs = 6 * num_nodes

        # 1. Identify fixed and free DOFs
        fixed_dofs = set()
        for bc in boundary_conditions:
            base_idx = 6 * bc.node_id
            # Support up to 6 DOFs, pad with True if not fully specified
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
            # All DOFs are fixed, displacement is zero
            return np.zeros(num_dofs), F.copy(), SolverDiagnostics(
                status=AnalysisStatus.SOLVED,
                message="All degrees of freedom are restrained."
            )

        # 2. Partition K matrix and F vector
        # Convert K to CSR format for fast row/column slicing
        K_csr = K.tocsr()
        
        K_ff = K_csr[free_dofs, :][:, free_dofs]
        F_f = F[free_dofs]

        # 3. Detect unconstrained DOFs (rigid body modes / floating nodes)
        diagonal = K_ff.diagonal()
        zero_diag_indices = np.where(np.abs(diagonal) < 1e-9)[0]
        unconstrained_dofs = []
        if len(zero_diag_indices) > 0:
            for idx in zero_diag_indices:
                unconstrained_dofs.append(free_dofs[idx])

        if len(unconstrained_dofs) > 0:
            msg = f"Singular stiffness matrix detected. Unconstrained degrees of freedom exist: {unconstrained_dofs[:10]}"
            return np.zeros(num_dofs), np.zeros(num_dofs), SolverDiagnostics(
                status=AnalysisStatus.SINGULAR,
                message=msg,
                unconstrained_dofs=unconstrained_dofs
            )

        # 4. Solve system
        U_f = np.zeros(len(free_dofs))
        try:
            U_f = spla.spsolve(K_ff, F_f)
            
            # Check for NaN or Inf in result indicating singular matrix
            if np.any(np.isnan(U_f)) or np.any(np.isinf(U_f)):
                raise ValueError("Solver returned invalid (NaN/Inf) displacement results.")
        except Exception as e:
            return np.zeros(num_dofs), np.zeros(num_dofs), SolverDiagnostics(
                status=AnalysisStatus.SINGULAR,
                message=f"Solver failed to converge due to singular stiffness: {str(e)}",
                unconstrained_dofs=free_dofs
            )

        # 5. Reconstruct full displacement vector
        U = np.zeros(num_dofs)
        U[free_dofs] = U_f

        # 6. Compute reactions: R = K * U - F
        R = K_csr @ U - F

        # Diagnostics summary
        residual = np.linalg.norm(K_csr @ U - F - R)
        max_disp = float(np.max(np.abs(U)))

        diagnostics = SolverDiagnostics(
            status=AnalysisStatus.SOLVED,
            message="Solve completed successfully.",
            residual_norm=float(residual),
            max_displacement=max_disp
        )

        return U, R, diagnostics
