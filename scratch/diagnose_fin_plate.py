import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from steeljoint.io.project_io import ProjectIO
from steeljoint.cbfem.model_builder import CBFEMBuilder

def diagnose():
    input_file = "examples/fin_plate_shear_connection.json"
    project, _ = ProjectIO.load_project(input_file)
    model = CBFEMBuilder.build_analysis_model(project)
    
    num_nodes = len(model.nodes)
    num_dofs = 6 * num_nodes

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

    F_ext_full = np.zeros(num_dofs)
    for load in model.loads:
        base_idx = 6 * load.node_id
        F_ext_full[base_idx] += load.fx
        F_ext_full[base_idx + 1] += load.fy
        F_ext_full[base_idx + 2] += load.fz

    U = np.zeros(num_dofs)
    F_step = 0.2 * F_ext_full

    for iteration in range(1, 4):
        # 1. Update spring active states
        num_contact_active = 0
        num_contact_inactive = 0
        num_bolt_active = 0
        num_bolt_inactive = 0
        
        for spring in model.springs:
            delta = spring.update_state(U)
            s_type = getattr(spring, 'spring_type', 'weld')
            f_tension_max = getattr(spring, 'f_tension_max', 1e9)
            if s_type == 'contact':
                if delta <= 0.0:
                    spring.active = True
                    num_contact_active += 1
                else:
                    spring.active = False
                    num_contact_inactive += 1
            elif s_type == 'bolt':
                if delta >= 0.0:
                    spring.active = True
                    num_bolt_active += 1
                    delta_y = f_tension_max / max(1e-3, spring.k_axial)
                    if delta > delta_y:
                        spring.k_axial_tangent = 1e-4 * spring.k_axial
                    else:
                        spring.k_axial_tangent = spring.k_axial
                else:
                    spring.active = False
                    num_bolt_inactive += 1

        print(f"\n--- Iteration {iteration} ---")
        print(f"Contact springs: active={num_contact_active}, inactive={num_contact_inactive}")
        print(f"Bolt springs: active={num_bolt_active}, inactive={num_bolt_inactive}")

        # 2. Assemble tangent stiffness
        row_indices, col_indices, matrix_data = [], [], []
        for elem in model.elements:
            k_elem = elem.compute_stiffness()
            dofs = elem.get_node_dofs()
            for i in range(18):
                for j in range(18):
                    row_indices.append(dofs[i]); col_indices.append(dofs[j]); matrix_data.append(k_elem[i, j])
        for spring in model.springs:
            orig_k_axial = spring.k_axial
            if getattr(spring, 'spring_type', 'weld') == 'bolt' and spring.active:
                spring.k_axial = getattr(spring, 'k_axial_tangent', orig_k_axial)
            k_elem = spring.compute_stiffness()
            spring.k_axial = orig_k_axial
            dofs = spring.get_node_dofs()
            for i in range(12):
                for j in range(12):
                    row_indices.append(dofs[i]); col_indices.append(dofs[j]); matrix_data.append(k_elem[i, j])

        K_tan = sp.coo_matrix((matrix_data, (row_indices, col_indices)), shape=(num_dofs, num_dofs)).tocsr()

        # 3. Compute F_int
        F_int = np.zeros(num_dofs)
        for elem in model.elements:
            F_int[elem.get_node_dofs()] += elem.compute_stiffness() @ U[elem.get_node_dofs()]
        for spring in model.springs:
            dofs = spring.get_node_dofs()
            U_elem = U[dofs]
            p1 = spring.node_coords[0]; p2 = spring.node_coords[1]; v_axis = p2 - p1; length = np.linalg.norm(v_axis)
            ux = v_axis / length if length > 1e-6 else np.array([1.0, 0.0, 0.0])
            ref = np.array([1.0, 0.0, 0.0]) if abs(ux[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            uy = np.cross(ux, ref); uy = uy / np.linalg.norm(uy); uz = np.cross(ux, uy); R_rot = np.column_stack((ux, uy, uz))
            T_spring = np.zeros((12, 12))
            for i in range(4): T_spring[3*i : 3*i+3, 3*i : 3*i+3] = R_rot.T
            u_loc_3d = T_spring @ U_elem
            du_loc_x = u_loc_3d[6] - u_loc_3d[0]
            du_loc_y = u_loc_3d[7] - u_loc_3d[1]
            du_loc_z = u_loc_3d[8] - u_loc_3d[2]
            s_type = getattr(spring, 'spring_type', 'weld')
            f_tension_max = getattr(spring, 'f_tension_max', 1e9)
            F_a, F_sy, F_sz = 0.0, 0.0, 0.0
            if s_type == 'contact':
                if du_loc_x <= 0.0: F_a = spring.k_axial * du_loc_x
            elif s_type == 'bolt':
                if du_loc_x >= 0.0:
                    delta_y = f_tension_max / max(1e-3, spring.k_axial)
                    if du_loc_x > delta_y: F_a = f_tension_max + 1e-4 * spring.k_axial * (du_loc_x - delta_y)
                    else: F_a = spring.k_axial * du_loc_x
                    F_sy = spring.k_shear * du_loc_y
                    F_sz = spring.k_shear * du_loc_z
            else:
                F_a = spring.k_axial * du_loc_x
                F_sy = spring.k_shear * du_loc_y
                F_sz = spring.k_shear * du_loc_z
            f_int_loc = np.array([-F_a, -F_sy, -F_sz, 0, 0, 0, F_a, F_sy, F_sz, 0, 0, 0])
            F_int[dofs] += T_spring.T @ f_int_loc

        R = F_step - F_int
        K_ff = K_tan[free_dofs, :][:, free_dofs]
        R_f = R[free_dofs]

        print(f"Residual Norm: {np.linalg.norm(R_f):.6e}")
        
        # Check convergence metrics
        res_norm = np.linalg.norm(R_f)
        ext_norm = np.linalg.norm(F_step[free_dofs])
        rel_res = res_norm / max(1.0, ext_norm)
        print(f"rel_res check: {rel_res:.6e}")

        try:
            dU_f = spla.spsolve(K_ff, R_f)
        except Exception as e:
            print(f"Solve failed: {e}")
            break

        dU = np.zeros(num_dofs)
        dU[free_dofs] = dU_f
        U += dU

if __name__ == '__main__':
    diagnose()
