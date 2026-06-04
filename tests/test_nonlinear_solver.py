import pytest
import numpy as np
from steeljoint.geometry.kernel import Point3D, LocalCoordinateSystem
from steeljoint.meshing.mesh_model import MeshNode, Mesh
from steeljoint.fem.elements import FlatShellTriangle3D
from steeljoint.fem.spring import SpringElement3D
from steeljoint.fem.loads import NodalLoad
from steeljoint.fem.boundary_conditions import BoundaryCondition
from steeljoint.cbfem.model_builder import AnalysisModel
from steeljoint.fem.solver_nonlinear import NonlinearStaticSolver, NonlinearAnalysisSettings

def test_contact_spring_nonlinear_behavior():
    # Model: 2 nodes connected by a contact spring
    # Node 0 is fixed. Node 1 is loaded.
    model = AnalysisModel()
    model.nodes = [
        MeshNode(id=0, x=0.0, y=0.0, z=0.0),
        MeshNode(id=1, x=10.0, y=0.0, z=0.0) # Separation along X
    ]

    # Contact spring along X axis (axial stiffness = 10,000 N/mm)
    spring = SpringElement3D(
        id=0,
        node_ids=[0, 1],
        node_coords=[model.nodes[0].to_array(), model.nodes[1].to_array()],
        k_axial=10000.0,
        k_shear=0.0
    )
    spring.spring_type = "contact"
    model.springs.append(spring)

    # Restrain Node 0 completely
    model.boundary_conditions.append(
        BoundaryCondition(node_id=0, fixed_dofs=[True, True, True, True, True, True])
    )
    # Restrain Node 1 transversely (Y, Z, and all rotations) to avoid rigid body modes
    model.boundary_conditions.append(
        BoundaryCondition(node_id=1, fixed_dofs=[False, True, True, True, True, True])
    )

    # SCENARIO A: Compression loading (fx = -5000.0 N, pushing Node 1 towards Node 0)
    # Contact should turn ON, acting as a linear spring.
    model.loads = [NodalLoad(node_id=1, fx=-5000.0)]
    
    settings = NonlinearAnalysisSettings(max_steps=5, max_iterations=10)
    result = NonlinearStaticSolver.solve_nonlinear(model, settings)
    
    assert result.converged is True
    # delta = -5000 / 10000 = -0.5 mm
    assert pytest.approx(result.U[6 * 1]) == -0.5

    # SCENARIO B: Tension loading (fx = +5000.0 N, pulling Node 1 away from Node 0)
    # Contact should turn OFF. Since Node 1 is free in X, the solver will see zero tangent stiffness.
    # To check that it correctly turns OFF without singularity (or detects singularity if unconstrained),
    # let's add a very weak backup stiffness to Node 1's X direction (e.g. 1.0 N/mm) via a weak spring
    # so it has a valid equilibrium state in tension.
    weak_spring = SpringElement3D(
        id=1,
        node_ids=[0, 1],
        node_coords=[model.nodes[0].to_array(), model.nodes[1].to_array()],
        k_axial=1.0, # Very weak backup spring
        k_shear=0.0
    )
    weak_spring.spring_type = "weld"  # Bilateral elastic always active
    model.springs.append(weak_spring)

    model.loads = [NodalLoad(node_id=1, fx=5000.0)]
    result = NonlinearStaticSolver.solve_nonlinear(model, settings)
    
    assert result.converged is True
    # Contact spring is OFF, only weak_spring is ON.
    # Displacement delta = 5000 / 1.0 = 5000 mm
    assert pytest.approx(result.U[6 * 1], rel=1e-3) == 5000.0

def test_bolt_spring_yielding():
    # Model: 2 nodes connected by a bolt spring
    # Node 0 fixed, Node 1 loaded in tension (+X)
    model = AnalysisModel()
    model.nodes = [
        MeshNode(id=0, x=0.0, y=0.0, z=0.0),
        MeshNode(id=1, x=10.0, y=0.0, z=0.0)
    ]

    # Bolt spring (axial stiffness = 10,000 N/mm, design tension capacity = 5000 N)
    spring = SpringElement3D(
        id=0,
        node_ids=[0, 1],
        node_coords=[model.nodes[0].to_array(), model.nodes[1].to_array()],
        k_axial=10000.0,
        k_shear=0.0
    )
    spring.spring_type = "bolt"
    spring.f_tension_max = 5000.0
    model.springs.append(spring)

    # Restraints
    model.boundary_conditions.append(
        BoundaryCondition(node_id=0, fixed_dofs=[True, True, True, True, True, True])
    )
    model.boundary_conditions.append(
        BoundaryCondition(node_id=1, fixed_dofs=[False, True, True, True, True, True])
    )

    # Pull with a load below yield capacity: fx = 3000.0 N
    # Should behave elastically: delta = 3000 / 10000 = 0.3 mm
    model.loads = [NodalLoad(node_id=1, fx=3000.0)]
    settings = NonlinearAnalysisSettings(max_steps=5, max_iterations=15)
    result = NonlinearStaticSolver.solve_nonlinear(model, settings)
    assert result.converged is True
    assert pytest.approx(result.U[6 * 1]) == 0.3

    # Pull with a load above yield capacity: fx = 6000.0 N (yield limit = 5000 N)
    # The bolt yields. It carries 5000 N force. The remainder (1000 N) is carried by the post-yield
    # tangent stiffness (which is 1e-4 * k_axial = 1.0 N/mm).
    # Expected elongation: delta = delta_y + (fx - f_tension_max) / k_tangent
    # delta_y = 5000 / 10000 = 0.5 mm
    # post-yield elongation = (6000 - 5000) / 1.0 = 1000 mm
    # Total elongation = 1000.5 mm
    model.loads = [NodalLoad(node_id=1, fx=6000.0)]
    result = NonlinearStaticSolver.solve_nonlinear(model, settings)
    assert result.converged is True
    assert pytest.approx(result.U[6 * 1], rel=1e-3) == 1000.5
