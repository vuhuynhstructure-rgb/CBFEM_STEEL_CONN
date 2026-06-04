import numpy as np
from typing import List, Tuple
from steeljoint.domain.exceptions import SolverError
from steeljoint.geometry.kernel import Point3D, LocalCoordinateSystem

class Element:
    """Base class for finite elements in the solver."""
    def compute_stiffness(self) -> np.ndarray:
        raise NotImplementedError()

    def get_node_dofs(self) -> List[int]:
        raise NotImplementedError()

class ConstantStrainTriangle3D(Element):
    """
    3-node Constant Strain Triangle (CST) element formulated with 6 DOFs per node.
    Membrane stiffness only, with weak out-of-plane and rotational stabilization.
    """
    def __init__(
        self,
        id: int,
        node_ids: List[int],
        node_coords: List[np.ndarray],  # 3D global coordinates
        thickness: float,
        E: float,
        nu: float,
        lcs: LocalCoordinateSystem,
        fy: float = 235.0,
        H: float = 1000.0
    ):
        self.id = id
        self.node_ids = node_ids
        self.node_coords = node_coords
        self.thickness = thickness
        self.E = E
        self.nu = nu
        self.lcs = lcs
        self.fy = fy
        self.H = H

        # Plasticity state variables
        self.stress = np.zeros(3)      # [sigma_x, sigma_y, tau_xy]
        self.peeq = 0.0                # equivalent plastic strain
        self.stress_n = np.zeros(3)    # converged stress from previous step
        self.peeq_n = 0.0              # converged plastic strain from previous step

        # Elastic constitutive matrix
        self.D_elastic = (self.E / (1.0 - self.nu**2)) * np.array([
            [1.0, self.nu, 0.0],
            [self.nu, 1.0, 0.0],
            [0.0, 0.0, (1.0 - self.nu) / 2.0]
        ])
        self.D_ep = self.D_elastic.copy()

    def get_node_dofs(self) -> List[int]:
        """Returns the global 6-DOF indices associated with this element's nodes."""
        dofs = []
        for nid in self.node_ids:
            # 6 DOFs per node: u, v, w, theta_x, theta_y, theta_z
            dofs.extend([6 * nid, 6 * nid + 1, 6 * nid + 2, 6 * nid + 3, 6 * nid + 4, 6 * nid + 5])
        return dofs

    def update_plasticity_state(self, U: np.ndarray, U_n: np.ndarray):
        """Updates stress, peeq, and D_ep based on current and previous global displacements."""
        ux = self.lcs.axis_x.to_array()
        uy = self.lcs.axis_y.to_array()
        uz = self.lcs.axis_z.to_array()
        R = np.column_stack((ux, uy, uz))

        T = np.zeros((18, 18))
        for i in range(3):
            T[6*i : 6*i+3, 6*i : 6*i+3] = R.T
            T[6*i+3 : 6*i+6, 6*i+3 : 6*i+6] = R.T

        u_glob = np.zeros(18)
        u_glob_n = np.zeros(18)
        for i, nid in enumerate(self.node_ids):
            if 6 * nid + 5 < len(U):
                u_glob[6*i : 6*i+6] = U[6*nid : 6*nid+6]
            if 6 * nid + 5 < len(U_n):
                u_glob_n[6*i : 6*i+6] = U_n[6*nid : 6*nid+6]

        u_loc = T @ u_glob
        u_loc_n = T @ u_glob_n

        u_loc_2d = np.zeros(6)
        u_loc_2d_n = np.zeros(6)
        for i in range(3):
            u_loc_2d[2*i] = u_loc[6*i]
            u_loc_2d[2*i+1] = u_loc[6*i+1]
            u_loc_2d_n[2*i] = u_loc_n[6*i]
            u_loc_2d_n[2*i+1] = u_loc_n[6*i+1]

        local_coords = []
        for gc in self.node_coords:
            p_glob = Point3D(x=gc[0], y=gc[1], z=gc[2])
            p_loc = self.lcs.transform_global_to_local(p_glob)
            local_coords.append(np.array([p_loc.x, p_loc.y]))

        x1, y1 = local_coords[0]
        x2, y2 = local_coords[1]
        x3, y3 = local_coords[2]

        A = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if abs(A) < 1e-9:
            return

        b1, b2, b3 = y2 - y3, y3 - y1, y1 - y2
        c1, c2, c3 = x3 - x2, x1 - x3, x2 - x1

        B = (1.0 / (2.0 * A)) * np.array([
            [b1, 0.0, b2, 0.0, b3, 0.0],
            [0.0, c1, 0.0, c2, 0.0, c3],
            [c1, b1, c2, b2, c3, b3]
        ])

        delta_u = u_loc_2d - u_loc_2d_n
        delta_strain = B @ delta_u

        # Radial Return Mapping
        stress_trial = self.stress_n + self.D_elastic @ delta_strain
        vm_trial = np.sqrt(stress_trial[0]**2 - stress_trial[0]*stress_trial[1] + stress_trial[1]**2 + 3*stress_trial[2]**2)

        H = getattr(self, 'H', 1000.0)
        sig_y = self.fy + H * self.peeq_n

        if vm_trial <= sig_y:
            self.stress = stress_trial
            self.peeq = self.peeq_n
            self.D_ep = self.D_elastic.copy()
        else:
            delta_peeq = (vm_trial - sig_y) / (self.E + H)
            self.peeq = self.peeq_n + delta_peeq
            r = (self.fy + H * self.peeq) / max(1e-9, vm_trial)
            self.stress = r * stress_trial
            stiffness_reduction = r + (1.0 - r) * 0.01
            self.D_ep = stiffness_reduction * self.D_elastic

    def compute_internal_force(self, u_glob: np.ndarray) -> np.ndarray:
        """Computes local internal force vector from elasto-plastic stress and rotates to global."""
        ux = self.lcs.axis_x.to_array()
        uy = self.lcs.axis_y.to_array()
        uz = self.lcs.axis_z.to_array()
        R = np.column_stack((ux, uy, uz))

        T = np.zeros((18, 18))
        for i in range(3):
            T[6*i : 6*i+3, 6*i : 6*i+3] = R.T
            T[6*i+3 : 6*i+6, 6*i+3 : 6*i+6] = R.T

        u_loc = T @ u_glob

        local_coords = []
        for gc in self.node_coords:
            p_glob = Point3D(x=gc[0], y=gc[1], z=gc[2])
            p_loc = self.lcs.transform_global_to_local(p_glob)
            local_coords.append(np.array([p_loc.x, p_loc.y]))

        x1, y1 = local_coords[0]
        x2, y2 = local_coords[1]
        x3, y3 = local_coords[2]

        A = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if abs(A) < 1e-9:
            return np.zeros(18)

        b1, b2, b3 = y2 - y3, y3 - y1, y1 - y2
        c1, c2, c3 = x3 - x2, x1 - x3, x2 - x1

        B = (1.0 / (2.0 * A)) * np.array([
            [b1, 0.0, b2, 0.0, b3, 0.0],
            [0.0, c1, 0.0, c2, 0.0, c3],
            [c1, b1, c2, b2, c3, b3]
        ])

        f_mem = self.thickness * abs(A) * (B.T @ self.stress)

        f_int_loc = np.zeros(18)
        stabilization_stiffness = 1000.0
        rot_stabilization = 1e-3 * self.E * self.thickness

        for i in range(3):
            f_int_loc[6*i : 6*i+2] = f_mem[2*i : 2*i+2]
            f_int_loc[6*i+2] = stabilization_stiffness * u_loc[6*i+2]
            f_int_loc[6*i+3 : 6*i+6] = rot_stabilization * u_loc[6*i+3 : 6*i+6]

        return T.T @ f_int_loc

    def compute_stiffness(self) -> np.ndarray:
        """Computes 18x18 global stiffness matrix (membrane elasto-plastic with stabilization)."""
        local_coords = []
        for gc in self.node_coords:
            p_glob = Point3D(x=gc[0], y=gc[1], z=gc[2])
            p_loc = self.lcs.transform_global_to_local(p_glob)
            local_coords.append(np.array([p_loc.x, p_loc.y]))

        x1, y1 = local_coords[0]
        x2, y2 = local_coords[1]
        x3, y3 = local_coords[2]

        A = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if abs(A) < 1e-9:
            raise SolverError(f"CST Element {self.id} has degenerate area: {A:.4e}")

        # Membrane stiffness (6x6)
        b1, b2, b3 = y2 - y3, y3 - y1, y1 - y2
        c1, c2, c3 = x3 - x2, x1 - x3, x2 - x1

        B = (1.0 / (2.0 * A)) * np.array([
            [b1, 0.0, b2, 0.0, b3, 0.0],
            [0.0, c1, 0.0, c2, 0.0, c3],
            [c1, b1, c2, b2, c3, b3]
        ])

        K_membrane = self.thickness * abs(A) * (B.T @ self.D_ep @ B)

        # Assemble into 18x18 local stiffness matrix
        K_loc = np.zeros((18, 18))
        stabilization_stiffness = 1000.0  # 1000 N/mm for out-of-plane translation
        rot_stabilization = 1e-3 * self.E * self.thickness  # Weak rotational stabilizer

        for i in range(3):
            for j in range(3):
                # Copy membrane DOFs (local index 0, 1 -> global index 6*i, 6*i+1)
                K_loc[6*i : 6*i+2, 6*j : 6*j+2] = K_membrane[2*i : 2*i+2, 2*j : 2*j+2]
            
            # Out-of-plane displacement w (index 2)
            K_loc[6*i+2, 6*i+2] = stabilization_stiffness
            # Rotations (index 3, 4, 5)
            K_loc[6*i+3, 6*i+3] = rot_stabilization
            K_loc[6*i+4, 6*i+4] = rot_stabilization
            K_loc[6*i+5, 6*i+5] = rot_stabilization

        # Transform to global coordinates
        ux = self.lcs.axis_x.to_array()
        uy = self.lcs.axis_y.to_array()
        uz = self.lcs.axis_z.to_array()
        R = np.column_stack((ux, uy, uz))  # Local to global rotation

        T = np.zeros((18, 18))
        for i in range(3):
            # Rotates translation vector [u, v, w]
            T[6*i : 6*i+3, 6*i : 6*i+3] = R.T
            # Rotates rotation vector [theta_x, theta_y, theta_z]
            T[6*i+3 : 6*i+6, 6*i+3 : 6*i+6] = R.T

        K_global = T.T @ K_loc @ T
        return K_global

class FlatShellTriangle3D(Element):
    """
    3-node Flat Shell Element combining CST plane-stress membrane
    and Discrete Kirchhoff Triangle (DKT) thin plate bending.
    Has 6 DOFs per node (total 18 DOFs): u, v, w, theta_x, theta_y, theta_z.
    """
    def __init__(
        self,
        id: int,
        node_ids: List[int],
        node_coords: List[np.ndarray],  # 3D global coordinates
        thickness: float,
        E: float,
        nu: float,
        lcs: LocalCoordinateSystem,
        fy: float = 235.0,
        H: float = 1000.0
    ):
        self.id = id
        self.node_ids = node_ids
        self.node_coords = node_coords
        self.thickness = thickness
        self.E = E
        self.nu = nu
        self.lcs = lcs
        self.fy = fy
        self.H = H

        # Plasticity state variables
        self.stress = np.zeros(3)      # [sigma_x, sigma_y, tau_xy]
        self.peeq = 0.0                # equivalent plastic strain
        self.stress_n = np.zeros(3)    # converged stress from previous step
        self.peeq_n = 0.0              # converged plastic strain from previous step

        # Elastic constitutive matrix
        self.D_elastic = (self.E / (1.0 - self.nu**2)) * np.array([
            [1.0, self.nu, 0.0],
            [self.nu, 1.0, 0.0],
            [0.0, 0.0, (1.0 - self.nu) / 2.0]
        ])
        self.D_ep = self.D_elastic.copy()

    def get_node_dofs(self) -> List[int]:
        """Returns the global 6-DOF indices associated with this element's nodes."""
        dofs = []
        for nid in self.node_ids:
            dofs.extend([6 * nid, 6 * nid + 1, 6 * nid + 2, 6 * nid + 3, 6 * nid + 4, 6 * nid + 5])
        return dofs

    def update_plasticity_state(self, U: np.ndarray, U_n: np.ndarray):
        """Updates stress, peeq, and D_ep using plane-stress J2 plasticity return mapping."""
        ux = self.lcs.axis_x.to_array()
        uy = self.lcs.axis_y.to_array()
        uz = self.lcs.axis_z.to_array()
        R = np.column_stack((ux, uy, uz))

        T = np.zeros((18, 18))
        for i in range(3):
            T[6*i : 6*i+3, 6*i : 6*i+3] = R.T
            T[6*i+3 : 6*i+6, 6*i+3 : 6*i+6] = R.T

        u_glob = np.zeros(18)
        u_glob_n = np.zeros(18)
        for i, nid in enumerate(self.node_ids):
            if 6 * nid + 5 < len(U):
                u_glob[6*i : 6*i+6] = U[6*nid : 6*nid+6]
            if 6 * nid + 5 < len(U_n):
                u_glob_n[6*i : 6*i+6] = U_n[6*nid : 6*nid+6]

        u_loc = T @ u_glob
        u_loc_n = T @ u_glob_n

        u_loc_2d = np.zeros(6)
        u_loc_2d_n = np.zeros(6)
        for i in range(3):
            u_loc_2d[2*i] = u_loc[6*i]
            u_loc_2d[2*i+1] = u_loc[6*i+1]
            u_loc_2d_n[2*i] = u_loc_n[6*i]
            u_loc_2d_n[2*i+1] = u_loc_n[6*i+1]

        local_coords = []
        for gc in self.node_coords:
            p_glob = Point3D(x=gc[0], y=gc[1], z=gc[2])
            p_loc = self.lcs.transform_global_to_local(p_glob)
            local_coords.append(np.array([p_loc.x, p_loc.y]))

        x1, y1 = local_coords[0]
        x2, y2 = local_coords[1]
        x3, y3 = local_coords[2]

        A = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if abs(A) < 1e-9:
            return

        b1, b2, b3 = y2 - y3, y3 - y1, y1 - y2
        c1, c2, c3 = x3 - x2, x1 - x3, x2 - x1

        B_mem = (1.0 / (2.0 * A)) * np.array([
            [b1, 0.0, b2, 0.0, b3, 0.0],
            [0.0, c1, 0.0, c2, 0.0, c3],
            [c1, b1, c2, b2, c3, b3]
        ])

        delta_u = u_loc_2d - u_loc_2d_n
        delta_strain = B_mem @ delta_u

        # Radial Return Mapping
        stress_trial = self.stress_n + self.D_elastic @ delta_strain
        vm_trial = np.sqrt(stress_trial[0]**2 - stress_trial[0]*stress_trial[1] + stress_trial[1]**2 + 3*stress_trial[2]**2)

        H = getattr(self, 'H', 1000.0)
        sig_y = self.fy + H * self.peeq_n

        if vm_trial <= sig_y:
            self.stress = stress_trial
            self.peeq = self.peeq_n
            self.D_ep = self.D_elastic.copy()
        else:
            delta_peeq = (vm_trial - sig_y) / (self.E + H)
            self.peeq = self.peeq_n + delta_peeq
            r = (self.fy + H * self.peeq) / max(1e-9, vm_trial)
            self.stress = r * stress_trial
            stiffness_reduction = r + (1.0 - r) * 0.01
            self.D_ep = stiffness_reduction * self.D_elastic

    def compute_internal_force(self, u_glob: np.ndarray) -> np.ndarray:
        """Computes local internal force vector from stress and bending stiffness and rotates to global."""
        ux = self.lcs.axis_x.to_array()
        uy = self.lcs.axis_y.to_array()
        uz = self.lcs.axis_z.to_array()
        R = np.column_stack((ux, uy, uz))

        T = np.zeros((18, 18))
        for i in range(3):
            T[6*i : 6*i+3, 6*i : 6*i+3] = R.T
            T[6*i+3 : 6*i+6, 6*i+3 : 6*i+6] = R.T

        u_loc = T @ u_glob

        local_coords = []
        for gc in self.node_coords:
            p_glob = Point3D(x=gc[0], y=gc[1], z=gc[2])
            p_loc = self.lcs.transform_global_to_local(p_glob)
            local_coords.append(np.array([p_loc.x, p_loc.y]))

        x1, y1 = local_coords[0]
        x2, y2 = local_coords[1]
        x3, y3 = local_coords[2]

        A = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if abs(A) < 1e-9:
            return np.zeros(18)

        # Membrane internal force
        b1, b2, b3 = y2 - y3, y3 - y1, y1 - y2
        c1, c2, c3 = x3 - x2, x1 - x3, x2 - x1

        B_mem = (1.0 / (2.0 * A)) * np.array([
            [b1, 0.0, b2, 0.0, b3, 0.0],
            [0.0, c1, 0.0, c2, 0.0, c3],
            [c1, b1, c2, b2, c3, b3]
        ])

        f_mem = self.thickness * abs(A) * (B_mem.T @ self.stress)

        # Bending internal force
        u_bend = np.zeros(9)
        for i in range(3):
            u_bend[3*i] = u_loc[6*i + 2]     # w
            u_bend[3*i + 1] = u_loc[6*i + 3] # theta_x
            u_bend[3*i + 2] = u_loc[6*i + 4] # theta_y

        K_bending_dkt = self._compute_dkt_bending(x1, y1, x2, y2, x3, y3, abs(A))
        M_rot = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0]
        ])
        M_rot_elem = np.zeros((9, 9))
        for i in range(3):
            M_rot_elem[3*i : 3*i+3, 3*i : 3*i+3] = M_rot

        K_bending = M_rot_elem.T @ K_bending_dkt @ M_rot_elem
        f_bend = K_bending @ u_bend

        f_int_loc = np.zeros(18)
        drilling_stiffness = 1e-4 * self.E * self.thickness

        for i in range(3):
            f_int_loc[6*i : 6*i+2] = f_mem[2*i : 2*i+2]
            f_int_loc[6*i+2 : 6*i+5] = f_bend[3*i : 3*i+3]
            f_int_loc[6*i+5] = drilling_stiffness * u_loc[6*i+5]

        return T.T @ f_int_loc

    def compute_stiffness(self) -> np.ndarray:
        """Computes the 18x18 global stiffness matrix combining CST plane-stress membrane (tangent) and DKT bending."""
        # 1. Coordinate projection to local space
        local_coords = []
        for gc in self.node_coords:
            p_glob = Point3D(x=gc[0], y=gc[1], z=gc[2])
            p_loc = self.lcs.transform_global_to_local(p_glob)
            local_coords.append(np.array([p_loc.x, p_loc.y]))

        x1, y1 = local_coords[0]
        x2, y2 = local_coords[1]
        x3, y3 = local_coords[2]

        A = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if abs(A) < 1e-9:
            raise SolverError(f"FlatShell Element {self.id} has degenerate area: {A:.4e}")

        # 2. Membrane CST Tangent Stiffness (6x6)
        b1, b2, b3 = y2 - y3, y3 - y1, y1 - y2
        c1, c2, c3 = x3 - x2, x1 - x3, x2 - x1

        B_mem = (1.0 / (2.0 * A)) * np.array([
            [b1, 0.0, b2, 0.0, b3, 0.0],
            [0.0, c1, 0.0, c2, 0.0, c3],
            [c1, b1, c2, b2, c3, b3]
        ])

        K_membrane = self.thickness * abs(A) * (B_mem.T @ self.D_ep @ B_mem)

        # 3. DKT Bending Stiffness (9x9)
        K_bending_dkt = self._compute_dkt_bending(x1, y1, x2, y2, x3, y3, abs(A))

        # Rotate DKT DOFs [w, beta_x, beta_y] to physical DOFs [w, theta_x, theta_y]
        # beta_x = -theta_y, beta_y = theta_x
        M_rot = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0]
        ])
        M_rot_elem = np.zeros((9, 9))
        for i in range(3):
            M_rot_elem[3*i : 3*i+3, 3*i : 3*i+3] = M_rot

        K_bending = M_rot_elem.T @ K_bending_dkt @ M_rot_elem

        # 4. Assemble local 18x18 stiffness matrix
        K_loc = np.zeros((18, 18))
        drilling_stiffness = 1e-4 * self.E * self.thickness # drilling stabilizer

        for i in range(3):
            for j in range(3):
                # Copy membrane DOFs
                K_loc[6*i : 6*i+2, 6*j : 6*j+2] = K_membrane[2*i : 2*i+2, 2*j : 2*j+2]
                # Copy bending DOFs
                K_loc[6*i+2 : 6*i+5, 6*j+2 : 6*j+5] = K_bending[3*i : 3*i+3, 3*j : 3*j+3]

            # Drilling rotation DOF (theta_z)
            K_loc[6*i+5, 6*i+5] = drilling_stiffness

        # 5. Transform to global coordinates
        ux = self.lcs.axis_x.to_array()
        uy = self.lcs.axis_y.to_array()
        uz = self.lcs.axis_z.to_array()
        R = np.column_stack((ux, uy, uz))

        T = np.zeros((18, 18))
        for i in range(3):
            T[6*i : 6*i+3, 6*i : 6*i+3] = R.T
            T[6*i+3 : 6*i+6, 6*i+3 : 6*i+6] = R.T

        K_global = T.T @ K_loc @ T
        return K_global

    def _compute_dkt_bending(self, x1: float, y1: float, x2: float, y2: float, x3: float, y3: float, Area: float) -> np.ndarray:
        """Computes the 9x9 DKT bending stiffness matrix using 3-point Gaussian integration."""
        x23, x31, x12 = x2 - x3, x3 - x1, x1 - x2
        y23, y31, y12 = y2 - y3, y3 - y1, y1 - y2

        L23 = x23**2 + y23**2
        L31 = x31**2 + y31**2
        L12 = x12**2 + y12**2

        # DKT edge constraint coefficients
        a4, a5, a6 = -x23/L23, -x31/L31, -x12/L12
        b4, b5, b6 = 3*x23*y23/(4*L23), 3*x31*y31/(4*L31), 3*x12*y12/(4*L12)
        c4, c5, c6 = (x23**2 - 2*y23**2)/(4*L23), (x31**2 - 2*y31**2)/(4*L31), (x12**2 - 2*y12**2)/(4*L12)
        d4, d5, d6 = -y23/L23, -y31/L31, -y12/L12
        e4, e5, e6 = (y23**2 - 2*x23**2)/(4*L23), (y31**2 - 2*x31**2)/(4*L31), (y12**2 - 2*x12**2)/(4*L12)

        p4, p5, p6 = -6*x23/L23, -6*x31/L31, -6*x12/L12
        q4, q5, q6 = 3*x23*y23/L23, 3*x31*y31/L31, 3*x12*y12/L12
        r4, r5, r6 = 3*y23**2/L23, 3*y31**2/L31, 3*y12**2/L12
        t4, t5, t6 = -6*y23/L23, -6*y31/L31, -6*y12/L12

        # 3-point Gaussian integration rules for triangles
        # Points in area coordinates (xi, eta), sum of weights is 1.0 (relative to area)
        ips = [(1.6, 1.6), (2.3, 1.6), (1.6, 2.3)]  # normalized area coordinates scaled by 1/6
        ips = [(1.0/6.0, 1.0/6.0), (2.0/3.0, 1.0/6.0), (1.0/6.0, 2.0/3.0)]
        weights = [1.0/3.0, 1.0/3.0, 1.0/3.0] # Weights summing to 1.0

        # Bending Constitutive Matrix D_bend
        D_factor = (self.E * self.thickness**3) / (12.0 * (1.0 - self.nu**2))
        D = D_factor * np.array([
            [1.0, self.nu, 0.0],
            [self.nu, 1.0, 0.0],
            [0.0, 0.0, 0.5 * (1.0 - self.nu)]
        ])

        detJ = abs(x31 * y12 - x12 * y31)  # det(J) = 2 * Area
        inv_detJ = 1.0 / detJ

        def N_funcs(xi, eta):
            N1 = 2.0 * (1.0 - xi - eta) * (0.5 - xi - eta)
            N2 = xi * (2.0 * xi - 1.0)
            N3 = eta * (2.0 * eta - 1.0)
            N4 = 4.0 * xi * eta
            N5 = 4.0 * eta * (1.0 - xi - eta)
            N6 = 4.0 * xi * (1.0 - xi - eta)
            return N1, N2, N3, N4, N5, N6

        def dHxdxi(xi, eta):
            d1 = p6*(1.0-2.0*xi) + (p5-p6)*eta
            d2 = q6*(1.0-2.0*xi) - (q5+q6)*eta
            d3 = -4.0 + 6.0*(xi+eta) + r6*(1.0-2.0*xi) - eta*(r5+r6)
            d4 = -p6*(1.0-2.0*xi) + eta*(p4+p6)
            d5 = q6*(1.0-2.0*xi) - eta*(q6-q4)
            d6 = -2.0 + 6.0*xi + r6*(1.0-2.0*xi) + eta*(r4-r6)
            d7 = -eta*(p5+p4)
            d8 = eta*(q4-q5)
            d9 = -eta*(r5-r4)
            return np.array([d1, d2, d3, d4, d5, d6, d7, d8, d9])

        def dHydxi(xi, eta):
            d1 = t6*(1.0-2.0*xi) + eta*(t5-t6)
            d2 = 1.0 + r6*(1.0-2.0*xi) - eta*(r5+r6)
            d3 = -q6*(1.0-2.0*xi) + eta*(q5+q6)
            d4 = -t6*(1.0-2.0*xi) + eta*(t4+t6)
            d5 = -1.0 + r6*(1.0-2.0*xi) + eta*(r4-r6)
            d6 = -q6*(1.0-2.0*xi) - eta*(q4-q6)
            d7 = -eta*(t4+t5)
            d8 = eta*(r4-r5)
            d9 = -eta*(q4-q5)
            return np.array([d1, d2, d3, d4, d5, d6, d7, d8, d9])

        def dHxdeta(xi, eta):
            d1 = -p5*(1.0-2.0*eta) - xi*(p6-p5)
            d2 = q5*(1.0-2.0*eta) - xi*(q5+q6)
            d3 = -4.0 + 6.0*(xi+eta) + r5*(1.0-2.0*eta) - xi*(r5+r6)
            d4 = xi*(p4+p6)
            d5 = xi*(q4-q6)
            d6 = -xi*(r6-r4)
            d7 = p5*(1.0-2.0*eta) - xi*(p4+p5)
            d8 = q5*(1.0-2.0*eta) + xi*(q4-q5)
            d9 = -2.0 + 6.0*eta + r5*(1.0-2.0*eta) + xi*(r4-r5)
            return np.array([d1, d2, d3, d4, d5, d6, d7, d8, d9])

        def dHydeta(xi, eta):
            d1 = -t5*(1.0-2.0*eta) - xi*(t6-t5)
            d2 = 1.0 + r5*(1.0-2.0*eta) - xi*(r5+r6)
            d3 = -q5*(1.0-2.0*eta) + xi*(q5+q6)
            d4 = xi*(t4+t6)
            d5 = xi*(r4-r6)
            d6 = -xi*(q4-q6)
            d7 = t5*(1.0-2.0*eta) - xi*(t4+t5)
            d8 = -1.0 + r5*(1.0-2.0*eta) + xi*(r4-r5)
            d9 = -q5*(1.0-2.0*eta) - xi*(q4-q5)
            return np.array([d1, d2, d3, d4, d5, d6, d7, d8, d9])

        K_dkt = np.zeros((9, 9))
        for (xi, eta), w in zip(ips, weights):
            dhx_dxi = dHxdxi(xi, eta)
            dhx_deta = dHxdeta(xi, eta)
            dhy_dxi = dHydxi(xi, eta)
            dhy_deta = dHydeta(xi, eta)

            # Build B curvature-displacement matrix (3x9)
            # Row 0: beta_x,x
            # Row 1: beta_y,y
            # Row 2: beta_x,y + beta_y,x
            B_row0 = inv_detJ * (y31 * dhx_dxi + y12 * dhx_deta)
            B_row1 = inv_detJ * (-x31 * dhy_dxi - x12 * dhy_deta)
            B_row2 = inv_detJ * (-x31 * dhx_dxi - x12 * dhx_deta + y31 * dhy_dxi + y12 * dhy_deta)

            B = np.vstack((B_row0, B_row1, B_row2))

            K_dkt += w * (B.T @ D @ B) * Area

        return K_dkt
