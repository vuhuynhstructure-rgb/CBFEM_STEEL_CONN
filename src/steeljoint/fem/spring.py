import numpy as np
from typing import List
from steeljoint.domain.exceptions import SolverError

class SpringElement3D:
    """
    A 3D link spring element connecting two nodes in space.
    Has 6 DOFs per node (total 12 DOFs).
    Provides stiffness in local axial and two shear directions.
    """
    def __init__(
        self,
        id: int,
        node_ids: List[int],         # List of 2 node IDs [node1, node2]
        node_coords: List[np.ndarray], # [coord1, coord2] in 3D global
        k_axial: float,              # Axial stiffness (N/mm)
        k_shear: float               # Shear stiffness (N/mm) in perpendicular directions
    ):
        self.id = id
        self.node_ids = node_ids
        self.node_coords = node_coords
        self.k_axial = k_axial
        self.k_shear = k_shear
        self.current_displacement = 0.0 # Track axial elongation for nonlinear solver
        self.active = True              # Active status for nonlinear solver

    def get_node_dofs(self) -> List[int]:
        """Returns the global DOF indices associated with the spring's nodes."""
        dofs = []
        for nid in self.node_ids:
            # 6 DOFs per node: u, v, w, theta_x, theta_y, theta_z
            dofs.extend([6 * nid, 6 * nid + 1, 6 * nid + 2, 6 * nid + 3, 6 * nid + 4, 6 * nid + 5])
        return dofs

    def compute_stiffness(self) -> np.ndarray:
        """
        Computes the 12x12 spring element stiffness matrix in global coordinates.
        Uses spring axis as local X-axis.
        """
        p1 = self.node_coords[0]
        p2 = self.node_coords[1]
        v_axis = p2 - p1
        length = np.linalg.norm(v_axis)
        
        # If nodes are coincident, we define local axis as global X
        if length < 1e-6:
            ux = np.array([1.0, 0.0, 0.0])
        else:
            ux = v_axis / length

        # Generate orthogonal local coordinate system for rotation
        if abs(ux[0]) < 0.9:
            ref = np.array([1.0, 0.0, 0.0])
        else:
            ref = np.array([0.0, 1.0, 0.0])
        
        uy = np.cross(ux, ref)
        uy = uy / np.linalg.norm(uy)
        uz = np.cross(ux, uy)

        R = np.column_stack((ux, uy, uz)) # 3x3 local to global rotation

        # Local stiffness matrix block k_diag = diag(k_axial, k_shear, k_shear)
        # If not active (e.g. contact in tension, bolt in compression), stiffness is zero
        k_a = self.k_axial if self.active else 0.0
        k_s = self.k_shear if self.active else 0.0
        k_diag = np.diag([k_a, k_s, k_s])

        # Local stiffness matrix (12x12)
        K_loc = np.zeros((12, 12))
        K_loc[0:3, 0:3] = k_diag
        K_loc[6:9, 6:9] = k_diag
        K_loc[0:3, 6:9] = -k_diag
        K_loc[6:9, 0:3] = -k_diag

        # Construct block transformation T (12x12)
        # Rotates translations (0..2, 6..8) and rotations (3..5, 9..11) using R^T
        T = np.zeros((12, 12))
        for i in range(4):
            T[3*i : 3*i+3, 3*i : 3*i+3] = R.T

        # Transform to global: K_global = T^T * K_local * T
        K_global = T.T @ K_loc @ T
        return K_global

    def update_state(self, U: np.ndarray) -> float:
        """
        Updates the spring internal axial displacement based on global node displacements.
        Returns the elongation (positive for tension).
        """
        dofs = self.get_node_dofs()
        U_elem = U[dofs]
        
        # Local displacements
        p1 = self.node_coords[0]
        p2 = self.node_coords[1]
        v_axis = p2 - p1
        length = np.linalg.norm(v_axis)
        if length < 1e-6:
            ux = np.array([1.0, 0.0, 0.0])
        else:
            ux = v_axis / length

        # Displacements of both nodes
        u1_glob = U_elem[0:3]
        u2_glob = U_elem[6:9]
        
        # Project onto spring axis to get axial elongation
        u1_axial = np.dot(u1_glob, ux)
        u2_axial = np.dot(u2_glob, ux)
        
        self.current_displacement = u2_axial - u1_axial
        return self.current_displacement
