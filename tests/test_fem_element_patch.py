import pytest
import numpy as np
from steeljoint.geometry.kernel import Point3D, LocalCoordinateSystem, Vector3D
from steeljoint.meshing.mesh_model import MeshNode, Mesh, MeshElement
from steeljoint.fem.elements import ConstantStrainTriangle3D
from steeljoint.fem.assembler import FEMAssembler
from steeljoint.fem.boundary_conditions import BoundaryCondition
from steeljoint.fem.loads import NodalLoad
from steeljoint.fem.solver_linear import LinearStaticSolver
from steeljoint.fem.postprocess import FEMPostProcessor

def test_uniaxial_tension_patch_test():
    # Plate dimensions: 100 mm long, 50 mm wide, 10 mm thick
    # Nodes:
    # 3(0,50,0)  2(100,50,0)
    #
    # 0(0,0,0)   1(100,0,0)
    nodes = [
        MeshNode(id=0, x=0.0, y=0.0, z=0.0),
        MeshNode(id=1, x=100.0, y=0.0, z=0.0),
        MeshNode(id=2, x=100.0, y=50.0, z=0.0),
        MeshNode(id=3, x=0.0, y=50.0, z=0.0)
    ]
    
    # 2 triangular elements
    # Element 1: nodes 0, 1, 2
    # Element 2: nodes 0, 2, 3
    mesh_elements = [
        MeshElement(id=1, node_ids=[0, 1, 2], plate_id="PL1"),
        MeshElement(id=2, node_ids=[0, 2, 3], plate_id="PL1")
    ]
    mesh = Mesh(nodes=nodes, elements=mesh_elements)

    # Material properties
    E = 210000.0  # MPa
    nu = 0.3
    thickness = 10.0  # mm
    lcs = LocalCoordinateSystem() # Default global coordinates

    # Build Element models
    elements = [
        ConstantStrainTriangle3D(
            id=1,
            node_ids=[0, 1, 2],
            node_coords=[nodes[0].to_array(), nodes[1].to_array(), nodes[2].to_array()],
            thickness=thickness,
            E=E,
            nu=nu,
            lcs=lcs
        ),
        ConstantStrainTriangle3D(
            id=2,
            node_ids=[0, 2, 3],
            node_coords=[nodes[0].to_array(), nodes[2].to_array(), nodes[3].to_array()],
            thickness=thickness,
            E=E,
            nu=nu,
            lcs=lcs
        )
    ]

    # Loads: 50,000 N tension force at Node 1 and Node 2 in +X direction. Total force P = 100,000 N.
    nodal_loads = [
        NodalLoad(node_id=1, fx=50000.0),
        NodalLoad(node_id=2, fx=50000.0)
    ]

    # Boundary conditions:
    # Node 0 and 3 are fixed in X (left edge)
    # Node 0 is fixed in Y to prevent vertical rigid body translation
    # All nodes are fixed in Z out-of-plane translation to restrict to pure 2D plane-stress
    boundary_conditions = [
        BoundaryCondition(node_id=0, fixed_dofs=[True, True, True, True, True, True]),
        BoundaryCondition(node_id=1, fixed_dofs=[False, False, True, True, True, True]),
        BoundaryCondition(node_id=2, fixed_dofs=[False, False, True, True, True, True]),
        BoundaryCondition(node_id=3, fixed_dofs=[True, False, True, True, True, True])
    ]


    # Assemble K and F
    K, F = FEMAssembler.assemble(nodes, elements, nodal_loads, boundary_conditions)
    
    # Solve
    U, R, diag = LinearStaticSolver.solve(mesh, K, F, boundary_conditions)

    # Verify Solve Status
    assert diag.status == "Solved"
    
    # Verify elongation:
    # Area = b * t = 50 * 10 = 500 mm2
    # stress = P / Area = 100000 / 500 = 200 MPa
    # strain = stress / E = 200 / 210000 = 0.00095238
    # Elongation dL = strain * L = 0.00095238 * 100 = 0.095238 mm
    # Node 1 and 2 displacement in X must be dL
    assert pytest.approx(U[6 * 1]) == 0.095238
    assert pytest.approx(U[6 * 2]) == 0.095238

    # Verify reactions:
    # Reaction at Node 0 and 3 in X must sum to -100,000 N
    rx_total = R[6 * 0] + R[6 * 3]
    assert pytest.approx(rx_total) == -100000.0

    # Postprocess stresses
    stresses = FEMPostProcessor.compute_element_stresses(mesh, elements, U)
    
    # Element stress in X direction (sigma_x) must be exactly 200 MPa
    # And other stresses should be close to zero (pure tension)
    for elem_id, stress in stresses.items():
        sx, sy, txy, von_mises = stress
        assert pytest.approx(sx) == 200.0
        assert pytest.approx(sy, abs=1e-5) == 0.0
        assert pytest.approx(txy, abs=1e-5) == 0.0
        assert pytest.approx(von_mises) == 200.0
