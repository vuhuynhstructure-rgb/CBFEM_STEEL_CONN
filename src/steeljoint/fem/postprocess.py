import numpy as np
from typing import List, Dict, Tuple, Union
from steeljoint.domain.exceptions import SolverError
from steeljoint.meshing.mesh_model import Mesh
from steeljoint.fem.elements import FlatShellTriangle3D, ConstantStrainTriangle3D

class FEMPostProcessor:
    """Computes strain, stress, and von Mises fields from solver node displacements (6 DOFs/node)."""

    @staticmethod
    def compute_element_stresses(
        mesh: Mesh,
        elements: List[Union[FlatShellTriangle3D, ConstantStrainTriangle3D]],
        U: np.ndarray
    ) -> Dict[int, np.ndarray]:
        """
        Computes stress components for each CST or FlatShell element.
        Returns:
            element_stresses: Dict[element_id, array([sigma_x, sigma_y, tau_xy, von_mises])]
            where von_mises is the governing envelope of top and bottom fibers.
        """
        stresses = {}

        for elem in elements:
            # 1. Extract global displacements (size 18)
            u_glob = np.zeros(18)
            for i, nid in enumerate(elem.node_ids):
                if 6 * nid + 5 < len(U):
                    u_glob[6*i : 6*i+6] = U[6*nid : 6*nid+6]

            # 2. Rotate to local coordinates: u_loc = T * u_glob
            ux = elem.lcs.axis_x.to_array()
            uy = elem.lcs.axis_y.to_array()
            uz = elem.lcs.axis_z.to_array()
            R = np.column_stack((ux, uy, uz))

            T = np.zeros((18, 18))
            for i in range(3):
                T[6*i : 6*i+3, 6*i : 6*i+3] = R.T
                T[6*i+3 : 6*i+6, 6*i+3 : 6*i+6] = R.T

            u_loc_3d = T @ u_glob

            # 3. Extract 2D in-plane displacements (size 6)
            u_loc_2d = np.zeros(6)
            for i in range(3):
                u_loc_2d[2*i] = u_loc_3d[6*i]     # local x
                u_loc_2d[2*i+1] = u_loc_3d[6*i+1] # local y

            # 4. Formulate geometry and area
            local_coords = []
            for node_id in elem.node_ids:
                node = mesh.get_node_by_id(node_id)
                p_glob = node.to_point3d()
                p_loc = elem.lcs.transform_global_to_local(p_glob)
                local_coords.append(np.array([p_loc.x, p_loc.y]))

            x1, y1 = local_coords[0]
            x2, y2 = local_coords[1]
            x3, y3 = local_coords[2]

            A = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
            if abs(A) < 1e-9:
                stresses[elem.id] = np.zeros(4)
                continue

            # 5. Membrane strain-displacement B matrix (3x6)
            b1, b2, b3 = y2 - y3, y3 - y1, y1 - y2
            c1, c2, c3 = x3 - x2, x1 - x3, x2 - x1

            B_mem = (1.0 / (2.0 * A)) * np.array([
                [b1, 0.0, b2, 0.0, b3, 0.0],
                [0.0, c1, 0.0, c2, 0.0, c3],
                [c1, b1, c2, b2, c3, b3]
            ])

            # 6. Plane stress Constitutive Matrix D
            factor = elem.E / (1.0 - elem.nu**2)
            D = factor * np.array([
                [1.0, elem.nu, 0.0],
                [elem.nu, 1.0, 0.0],
                [0.0, 0.0, (1.0 - elem.nu) / 2.0]
            ])

            # 7. Compute membrane stress
            strain_mem = B_mem @ u_loc_2d
            stress_mem = D @ strain_mem  # [sigma_x, sigma_y, tau_xy]

            # 8. Compute bending stress if shell element
            stress_bend = np.zeros(3)
            if isinstance(elem, FlatShellTriangle3D):
                # Local bending DOFs at nodes
                # d_local_bending = [w_1, theta_x1, theta_y1, ...]
                u_bend = np.zeros(9)
                for i in range(3):
                    u_bend[3*i] = u_loc_3d[6*i + 2]     # w
                    u_bend[3*i + 1] = u_loc_3d[6*i + 3] # theta_x
                    u_bend[3*i + 2] = u_loc_3d[6*i + 4] # theta_y

                # Transform to DKT DOFs [w, beta_x, beta_y]
                M_rot = np.array([
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0],
                    [0.0, 1.0, 0.0]
                ])
                u_dkt = np.zeros(9)
                for i in range(3):
                    u_dkt[3*i : 3*i+3] = M_rot @ u_bend[3*i : 3*i+3]

                # Compute average curvatures over the 3 integration points
                ips = [(1.0/6.0, 1.0/6.0), (2.0/3.0, 1.0/6.0), (1.0/6.0, 2.0/3.0)]
                curvatures = np.zeros(3)
                
                x23, x31, x12 = x2 - x3, x3 - x1, x1 - x2
                y23, y31, y12 = y2 - y3, y3 - y1, y1 - y2
                detJ = abs(x31 * y12 - x12 * y31)
                inv_detJ = 1.0 / detJ

                p4, p5, p6 = -6*x23/L23_val(x23, y23), -6*x31/L23_val(x31, y31), -6*x12/L23_val(x12, y12)
                q4, q5, q6 = 3*x23*y23/L23_val(x23, y23), 3*x31*y31/L23_val(x31, y31), 3*x12*y12/L23_val(x12, y12)
                r4, r5, r6 = 3*y23**2/L23_val(x23, y23), 3*y31**2/L23_val(x31, y31), 3*y12**2/L23_val(x12, y12)
                t4, t5, t6 = -6*y23/L23_val(x23, y23), -6*y31/L23_val(x31, y31), -6*y12/L23_val(x12, y12)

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

                for xi, eta in ips:
                    dhx_dxi = dHxdxi(xi, eta)
                    dhx_deta = dHxdeta(xi, eta)
                    dhy_dxi = dHydxi(xi, eta)
                    dhy_deta = dHydeta(xi, eta)

                    B_row0 = inv_detJ * (y31 * dhx_dxi + y12 * dhx_deta)
                    B_row1 = inv_detJ * (-x31 * dhy_dxi - x12 * dhy_deta)
                    B_row2 = inv_detJ * (-x31 * dhx_dxi - x12 * dhx_deta + y31 * dhy_dxi + y12 * dhy_deta)

                    B_bend = np.vstack((B_row0, B_row1, B_row2))
                    curvatures += (B_bend @ u_dkt) / 3.0

                # Bending strain at top fiber = 0.5 * thickness * curvatures
                strain_bend = 0.5 * elem.thickness * curvatures
                stress_bend = D @ strain_bend

            # 9. Envelope top and bottom fiber stresses
            stress_top = stress_mem + stress_bend
            stress_bottom = stress_mem - stress_bend

            vm_top = np.sqrt(stress_top[0]**2 - stress_top[0]*stress_top[1] + stress_top[1]**2 + 3*stress_top[2]**2)
            vm_bottom = np.sqrt(stress_bottom[0]**2 - stress_bottom[0]*stress_bottom[1] + stress_bottom[1]**2 + 3*stress_bottom[2]**2)

            if vm_top >= vm_bottom:
                stresses[elem.id] = np.array([stress_top[0], stress_top[1], stress_top[2], vm_top])
            else:
                stresses[elem.id] = np.array([stress_bottom[0], stress_bottom[1], stress_bottom[2], vm_bottom])

        return stresses

def L23_val(dx, dy):
    val = dx**2 + dy**2
    return val if val > 1e-9 else 1.0
