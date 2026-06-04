import numpy as np
import scipy.sparse as sp
from steeljoint.io.project_io import ProjectIO
from steeljoint.cbfem.model_builder import CBFEMBuilder

def check():
    project, _ = ProjectIO.load_project("examples/fin_plate_shear_connection.json")
    model = CBFEMBuilder.build_analysis_model(project)
    
    num_nodes = len(model.nodes)
    num_dofs = 6 * num_nodes
    
    # 1. Let's set up fixed and free DOFs
    fixed_dofs = set()
    for bc in model.boundary_conditions:
        base_idx = 6 * bc.node_id
        bc_fixed = bc.fixed_dofs
        if len(bc_fixed) < 6:
            bc_fixed = bc_fixed + [True] * (6 - len(bc_fixed))
        for d in range(6):
            if bc_fixed[d]:
                fixed_dofs.add(base_idx + d)
    free_dofs = sorted(list(set(range(num_dofs)) - fixed_dofs))
    
    # Let's generate a random small displacement U that is 0 at fixed DOFs
    np.random.seed(42)
    U = np.zeros(num_dofs)
    U[free_dofs] = np.random.randn(len(free_dofs)) * 0.01  # small displacements (e.g. 0.01 mm)

    # 2. Make all springs active (elastic state)
    for spring in model.springs:
        spring.active = True
        
    # 3. Assemble K_tan (elastic)
    row_indices, col_indices, matrix_data = [], [], []
    for elem in model.elements:
        k_elem = elem.compute_stiffness()
        dofs = elem.get_node_dofs()
        for i in range(18):
            for j in range(18):
                row_indices.append(dofs[i]); col_indices.append(dofs[j]); matrix_data.append(k_elem[i, j])
    for spring in model.springs:
        k_elem = spring.compute_stiffness()
        dofs = spring.get_node_dofs()
        for i in range(12):
            for j in range(12):
                row_indices.append(dofs[i]); col_indices.append(dofs[j]); matrix_data.append(k_elem[i, j])
    K_tan = sp.coo_matrix((matrix_data, (row_indices, col_indices)), shape=(num_dofs, num_dofs)).tocsr()

    # 4. Compute F_int_linear = K_tan @ U
    F_int_linear = K_tan @ U

    # 5. Compute F_int from elements and springs using the formulas in solver_nonlinear.py
    F_int = np.zeros(num_dofs)
    for elem in model.elements:
        k_elem = elem.compute_stiffness()
        dofs = elem.get_node_dofs()
        F_int[dofs] += k_elem @ U[dofs]
        
    for spring in model.springs:
        dofs = spring.get_node_dofs()
        U_elem = U[dofs]
        
        # Geometry / local coordinates
        p1 = spring.node_coords[0]
        p2 = spring.node_coords[1]
        v_axis = p2 - p1
        length = np.linalg.norm(v_axis)
        ux = v_axis / length if length > 1e-6 else np.array([1.0, 0.0, 0.0])
        ref = np.array([1.0, 0.0, 0.0]) if abs(ux[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        uy = np.cross(ux, ref)
        uy = uy / np.linalg.norm(uy)
        uz = np.cross(ux, uy)
        R_rot = np.column_stack((ux, uy, uz))
        
        T_spring = np.zeros((12, 12))
        for i in range(4):
            T_spring[3*i : 3*i+3, 3*i : 3*i+3] = R_rot.T
            
        u_loc_3d = T_spring @ U_elem
        du_loc_x = u_loc_3d[6] - u_loc_3d[0]
        du_loc_y = u_loc_3d[7] - u_loc_3d[1]
        du_loc_z = u_loc_3d[8] - u_loc_3d[2]
        
        # Bilateral elastic internal force (active = True)
        F_a = spring.k_axial * du_loc_x
        F_sy = spring.k_shear * du_loc_y
        F_sz = spring.k_shear * du_loc_z
        
        f_int_loc = np.array([-F_a, -F_sy, -F_sz, 0, 0, 0, F_a, F_sy, F_sz, 0, 0, 0])
        F_int_glob = T_spring.T @ f_int_loc
        F_int[dofs] += F_int_glob

    # Compare
    diff = F_int - F_int_linear
    diff_free = diff[free_dofs]
    print(f"Norm of U: {np.linalg.norm(U):.6e}")
    print(f"Norm of F_int_linear: {np.linalg.norm(F_int_linear):.6e}")
    print(f"Norm of F_int: {np.linalg.norm(F_int):.6e}")
    print(f"Norm of difference: {np.linalg.norm(diff):.6e}")
    print(f"Norm of difference (free DOFs): {np.linalg.norm(diff_free):.6e}")
    
    # Let's print the max difference index and values
    max_idx = np.argmax(np.abs(diff))
    print(f"Max difference at DOF {max_idx}: linear={F_int_linear[max_idx]:.6e}, formula={F_int[max_idx]:.6e}, diff={diff[max_idx]:.6e}")

if __name__ == "__main__":
    check()
