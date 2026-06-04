import pytest
import numpy as np
from steeljoint.geometry.kernel import Point2D, Point3D, Vector3D, LocalCoordinateSystem
from steeljoint.domain.plates import Plate
from steeljoint.meshing.plate_mesher import PlateMesher
from steeljoint.fem.elements import FlatShellTriangle3D
from steeljoint.fem.assembler import FEMAssembler
from steeljoint.fem.solver_linear import LinearStaticSolver
from steeljoint.fem.boundary_conditions import BoundaryCondition
from steeljoint.fem.loads import NodalLoad
from steeljoint.meshing.mesh_model import MeshNode

def test_flat_shell_cantilever_bending():
    # Define a plate: 200 mm long (X), 50 mm wide (Y), 10 mm thick
    # E = 200,000 MPa, nu = 0.3
    # Nodal coordinates in local plate coordinates: x in [0, 200], y in [0, 50]
    vertices = [
        Point2D(x=0.0, y=0.0),
        Point2D(x=200.0, y=0.0),
        Point2D(x=200.0, y=50.0),
        Point2D(x=0.0, y=50.0)
    ]
    plate = Plate(
        id="PL_cantilever",
        thickness=10.0,
        material_id="S235",
        vertices_2d=vertices,
        lcs=LocalCoordinateSystem(
            origin=Point3D(x=0.0, y=0.0, z=0.0),
            axis_x=Vector3D(x=1.0, y=0.0, z=0.0),
            axis_y=Vector3D(x=0.0, y=1.0, z=0.0),
            axis_z=Vector3D(x=0.0, y=0.0, z=1.0)
        )
    )

    # Generate a regular grid mesh manually to make sure it is uniform
    # Nodes: 5 along X (0, 50, 100, 150, 200), 2 along Y (0, 50)
    # Total nodes = 10
    nodes = []
    node_coords_dict = {}
    node_id_counter = 0
    for x in [0.0, 50.0, 100.0, 150.0, 200.0]:
        for y in [0.0, 50.0]:
            nodes.append(MeshNode(id=node_id_counter, x=x, y=y, z=0.0))
            node_coords_dict[node_id_counter] = np.array([x, y, 0.0])
            node_id_counter += 1

    # Elements: Triangles forming the 4 rectangular blocks
    # Block i (from x=50*i to x=50*(i+1)):
    # Bottom nodes: 2*i, 2*(i+1)
    # Top nodes: 2*i+1, 2*(i+1)+1
    elements = []
    elem_id_counter = 0
    for i in range(4):
        n0 = 2*i
        n1 = 2*i+1
        n2 = 2*(i+1)
        n3 = 2*(i+1)+1
        
        # Triangle 1: n0, n2, n1
        elements.append(FlatShellTriangle3D(
            id=elem_id_counter,
            node_ids=[n0, n2, n1],
            node_coords=[node_coords_dict[n0], node_coords_dict[n2], node_coords_dict[n1]],
            thickness=10.0,
            E=200000.0,
            nu=0.3,
            lcs=plate.lcs
        ))
        elem_id_counter += 1

        # Triangle 2: n1, n2, n3
        elements.append(FlatShellTriangle3D(
            id=elem_id_counter,
            node_ids=[n1, n2, n3],
            node_coords=[node_coords_dict[n1], node_coords_dict[n2], node_coords_dict[n3]],
            thickness=10.0,
            E=200000.0,
            nu=0.3,
            lcs=plate.lcs
        ))
        elem_id_counter += 1

    # Boundary conditions: fix left edge (nodes 0 and 1)
    boundary_conditions = [
        BoundaryCondition(node_id=0, fixed_dofs=[True, True, True, True, True, True]),
        BoundaryCondition(node_id=1, fixed_dofs=[True, True, True, True, True, True])
    ]

    # Loading: tip shear force P = -500 N at each of the two tip nodes (8 and 9) along Z (total 1000 N)
    nodal_loads = [
        NodalLoad(node_id=8, fz=-500.0),
        NodalLoad(node_id=9, fz=-500.0)
    ]

    # Assemble and solve
    K, F = FEMAssembler.assemble(nodes, elements, nodal_loads, boundary_conditions)
    
    # Check that system is solved
    from steeljoint.meshing.mesh_model import Mesh
    mesh = Mesh(nodes=nodes, elements=[])

    U, R, diag = LinearStaticSolver.solve(mesh, K, F, boundary_conditions)
    assert diag.status.value == "Solved"

    # Tip displacements (w is index 6*nid + 2)
    w8 = U[6*8 + 2]
    w9 = U[6*9 + 2]
    w_avg = 0.5 * (w8 + w9)

    # Analytical tip deflection under out-of-plane tip load:
    # w = P * L^3 / (3 * E * I)
    # L = 200 mm, b = 50 mm, t = 10 mm, E = 200,000 MPa, nu = 0.3
    # I = b * t^3 / 12 = 50 * 10^3 / 12 = 4166.67 mm^4
    # w_theory = 1000 * 200^3 / (3 * 200000 * 4166.67) = 3.20 mm
    w_theory = -3.20
    
    # Compare with DKT. The DKT thin plate element should be close (usually within 10-15% for a coarse mesh)
    error = abs(w_avg - w_theory) / abs(w_theory)
    print(f"DKT Tip Deflection: {w_avg:.4f} mm, Theory: {w_theory:.4f} mm, Error: {error*100.0:.2f}%")
    assert error < 0.20 # Coarse mesh error should be under 20%
