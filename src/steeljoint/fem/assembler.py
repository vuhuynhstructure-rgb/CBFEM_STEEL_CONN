import numpy as np
import scipy.sparse as sp
from typing import List, Tuple, Union
from steeljoint.meshing.mesh_model import MeshNode
from steeljoint.fem.elements import Element
from steeljoint.fem.spring import SpringElement3D
from steeljoint.fem.loads import NodalLoad
from steeljoint.fem.boundary_conditions import BoundaryCondition

class FEMAssembler:
    """Assembles element stiffness matrices and forces into global system equations (6 DOFs per node)."""

    @staticmethod
    def assemble(
        nodes: List[MeshNode],
        elements: List[Union[Element, SpringElement3D]],
        nodal_loads: List[NodalLoad],
        boundary_conditions: List[BoundaryCondition]
    ) -> Tuple[sp.coo_matrix, np.ndarray]:
        """
        Assembles the global sparse stiffness matrix and load vector.
        Returns:
            K: assembled coo_matrix of size 6N x 6N
            F: global force vector of size 6N
        """
        num_nodes = len(nodes)
        num_dofs = 6 * num_nodes

        # Initialize lists for Coordinate format (COO) sparse assembly
        row_indices = []
        col_indices = []
        matrix_data = []

        # 1. Assemble elements and springs stiffnesses
        for elem in elements:
            k_elem = elem.compute_stiffness()
            dofs = elem.get_node_dofs()
            
            # Add to sparse list
            for i in range(len(dofs)):
                for j in range(len(dofs)):
                    row_indices.append(dofs[i])
                    col_indices.append(dofs[j])
                    matrix_data.append(k_elem[i, j])

        # Create COO matrix
        K = sp.coo_matrix((matrix_data, (row_indices, col_indices)), shape=(num_dofs, num_dofs))

        # 2. Assemble forces
        F = np.zeros(num_dofs)
        for load in nodal_loads:
            base_idx = 6 * load.node_id
            if base_idx + 5 < num_dofs:
                F[base_idx] += load.fx
                F[base_idx + 1] += load.fy
                F[base_idx + 2] += load.fz
                # Rotational loads if they exist
                F[base_idx + 3] += getattr(load, 'mx', 0.0)
                F[base_idx + 4] += getattr(load, 'my', 0.0)
                F[base_idx + 5] += getattr(load, 'mz', 0.0)

        return K, F
