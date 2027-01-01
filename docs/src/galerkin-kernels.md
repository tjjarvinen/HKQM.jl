# Galerkin discretization

## Coefficients and quadrature

On an element ``[l,r]``, the physical map is ``x=(l+r)/2+(r-l)\xi/2``,
``-1\le\xi\le1``. The ``p+1`` basis functions are Lagrange cardinal
polynomials of degree ``p`` at the selected nodes. Gauss–Legendre nodes are
roots of ``P_{p+1}`` and lie in the interior. Gauss–Lobatto–Legendre nodes
include ``\pm1``, with interior nodes at the zeros of ``P'_p``.
On Lobatto axes the interface cardinal functions from neighboring elements
share a coefficient and form a continuous global basis. For two degree-two
elements this gives the following local-to-global maps.

    element 1     1   2   3
    element 2             3   4   5

The three axes have independent widths and degrees. The grid field is a
three-index array over *global* nodes ``c_{ijk}``, with basis functions
``b_i^x(x)b_j^y(y)b_k^z(z)``. Quadrature points can differ from interpolation
nodes. For example, an exact-mass local potential uses an interior
Gauss–Legendre rule to sample the trial, test and potential on every element.

## Weak and projected operators

For each axis ``d``, assemble the element integrals
```math
(M_d)_{ij}=\int b_i^d b_j^d\,dx,\qquad (S_d)_{ij}=\int (b_i^d)'(b_j^d)'\,dx.
```
Use the tensor product ``M=M_z\otimes M_y\otimes M_x`` for x-fastest
storage. Then ``\langle u,v\rangle_M=u^\dagger Mv``.
The exact Lobatto mass uses a Gauss–Legendre rule exact for the product.
The lumped Lobatto metric evaluates the product at the interpolation nodes,
giving a diagonal mass with assembled nodal weights. Legendre interpolation
and quadrature give a diagonal exact mass in both modes.

The weak kinetic load has a stiffness matrix in one axis and mass
matrices in the other two, summed over all axes and scaled by
``\hbar^2/(2m)``. Projection therefore reduces each term to its
``M_d^{-1}S_d`` action. The Lobatto stiffness integrand has degree at most
``2p-2``, which the local Lobatto rule integrates exactly. Outer nodal
coefficients stay in the trial space. There is no imposed zero boundary
value or added boundary surface term in the weak kinetic form. Its natural
variational boundary treatment differs from the free-space Green operator
over a finite source box. Keep bound states localized and check box
sensitivity. Nodal derivatives used for analysis average adjacent traces
at shared Lobatto endpoints. Legendre grids support Green operations but
lack the continuous stiffness basis required by the modern electronic solvers.

For a real local multiplier ``v``, an element interpolation map ``B``
and quadrature weights ``w`` give the load
``B^\dagger\operatorname{diag}(wv)Bc``, scattered into global
coefficients before applying ``M^{-1}``. In the lumped case collocated
quadrature reduces it to nodal multiplication. In the exact case the
projected operator is self-adjoint in ``M``, and two successive projected
multiplications can differ from a single projection of their pointwise
product. This also matters for Coulomb and exchange products, variational
XC action and projected magnetic currents.

## Green load and mass projection

At auxiliary node ``t``, the Gaussian factor is a *weak* axis matrix,
```math
T^d_{ij}(t)=\int\!\int b_i^d(x)e^{-t^2(x-y)^2}b_j^d(y)\,dx\,dy.
```
For a source ``f`` represented by coefficients, the positive Yukawa load
and projected coefficients are
```math
 b=G_k f,\qquad
 G_k=\frac{2}{\sqrt\pi}\sum_{\nu=1}^q w_\nu e^{-k^2/(4t_\nu^2)}
             (T^z_\nu\otimes T^y_\nu\otimes T^x_\nu),
 \qquad u=M^{-1}b .
```
Use ``k=0`` for Poisson, with the screening multiplier defined to be one
at ``k=t=0``. The load pairs the convolved field with each test function.
The mass solve converts these moments to nodal coefficients. The load
has an additional volume unit relative to the projected field.
`poisson_load!` and `helmholtz_load!` assemble the load, and `project_load!`
inverts the metric in place. `apply_poisson` and `apply_helmholtz` combine
the stages. Their mutating forms take a destination separate from the source.

The next page derives the [Gaussian factors and auxiliary integral](kernel-integration.md).
