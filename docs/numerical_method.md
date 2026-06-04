# Numerical Method: CST (T3) Element Formulation

This document describes the finite element formulation used in SteelJoint CBFEM Pro for 2D plane-stress plates.

## 1. Constant Strain Triangle (CST) Element
The CST element is a 3-node triangular membrane element with 2 degrees of freedom per node ($u, v$).

### Displacement Interpolation
The displacement field $(u, v)$ inside the element is linearly interpolated from the nodal displacements:
$$u(x, y) = N_1 u_1 + N_2 u_2 + N_3 u_3$$
$$v(x, y) = N_1 v_1 + N_2 v_2 + N_3 v_3$$

where $N_i$ are the shape functions.

### Strain-Displacement Matrix ($B$)
The strains are constant inside the element and are given by:
$$\boldsymbol{\epsilon} = \begin{bmatrix} \epsilon_x \\ \epsilon_y \\ \gamma_{xy} \end{bmatrix} = \mathbf{B} \mathbf{d}$$

where $\mathbf{d} = [u_1, v_1, u_2, v_2, u_3, v_3]^T$, and $\mathbf{B}$ is a $3 \times 6$ constant matrix based on node coordinates.

### Elasticity Matrix ($D$)
For isotropic plane stress, the constitutive relation is:
$$\mathbf{D} = \frac{E}{1 - \nu^2} \begin{bmatrix} 1 & \nu & 0 \\ \nu & 1 & 0 \\ 0 & 0 & \frac{1 - \nu}{2} \end{bmatrix}$$

### Element Stiffness Matrix ($K_e$)
The element stiffness matrix is computed by integration:
$$\mathbf{K}_e = \int_V \mathbf{B}^T \mathbf{D} \mathbf{B} dV = t \cdot A \cdot \mathbf{B}^T \mathbf{D} \mathbf{B}$$

where $t$ is the plate thickness and $A$ is the element area.
