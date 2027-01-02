# Galerkin discretization

The free-space kernel maps a continuous source to a continuous field.
To use the map on a grid, we need a finite trial space and a rule to
represent the resulting field in that same space.

## Join element polynomials

Choose ``p+1`` nodes on each one-dimensional element. A cardinal
polynomial of degree ``p`` is one at its own node and zero at the other
nodes. The coefficients are therefore the values of the interpolant at
the nodes. A shared Lobatto endpoint uses one coefficient on both
elements, so the resulting function is continuous. An axis of ``N``
equal-degree elements has ``Np+1`` distinct nodes.

Let ``b_i^d`` denote the assembled basis on axis ``d``. The spatial
basis and interpolant are
```math
B_{ijl}(\mathbf r)=b_i^x(x)b_j^y(y)b_l^z(z),
\qquad u_h=\sum_{ijl}c_{ijl}B_{ijl}.
```
Legendre nodes lie inside each element, so they give a discontinuous
basis usable for Green operations. The electronic kinetic form uses
the continuous Lobatto basis.

## Represent weak loads in the basis

For a field ``v``, first pair it with each test function to obtain
``\ell_i=\langle B_i,v\rangle``. The projected field has coefficients
``u`` chosen to reproduce those integrals.
```math
M u=\ell,\qquad M_{ij}=\langle B_i,B_j\rangle .
```
The product basis gives ``M=M_z\otimes M_y\otimes M_x`` with x
varying fastest. For coefficient vectors the inner product is
``c^\dagger M d``.

Interpolation nodes define the basis, while quadrature nodes determine
which products are integrated accurately. Exact Lobatto mass uses
Gauss–Legendre quadrature for the degree-``2p`` products. Using the
Lobatto nodes for quadrature gives the diagonal lumped mass. Legendre
collocation integrates the mass exactly.

To form the kinetic load use the axis stiffness matrices
```math
(S_d)_{ij}=\int (b_i^d)'(b_j^d)'\,dx_d .
```
The gradient pairing contributes one stiffness and two transverse
mass matrices for each axis, all scaled by ``a=\hbar^2/(2m)``.
Mass projection leaves the axis actions ``a M_d^{-1}S_d``.
Lobatto quadrature integrates these degree-``(2p-2)`` products exactly.
The weak form keeps outer nodal coefficients and has natural variational
boundary treatment. It and the free-space inverse over a finite source
represent different boundary constructions. Test box sensitivity for
orbitals with appreciable amplitudes near the edge.

For local multiplication, let ``Q`` evaluate element basis functions
at the quadrature nodes and let ``w`` be their weights. Multiplying by
a potential with quadrature values ``v`` gives the element load
```math
\ell_e=Q^\dagger\operatorname{diag}(wv)Q c_e.
```
Scatter loads into the global vector and project with ``M^{-1}``.
Real multipliers yield self-adjoint operators in the metric. With lumped
collocation the operation reduces to nodal multiplication. In general,
projecting after each multiplication can differ from projecting a combined
pointwise product.

## Project the Green convolution

For one value of the shared parameter ``t``, form the axis matrices
```math
T^d_{ij}(t)=\int\!\int b_i^d(x)e^{-t^2(x-y)^2}b_j^d(y)\,dx\,dy.
```
Here ``x,y`` are target and source coordinates along axis ``d``.
The product of three factors integrates the positive Gaussian kernel
against the source and test bases. With auxiliary quadrature
``(t_\nu,w_\nu)``, the source coefficients ``f`` yield
```math
\begin{aligned}
\ell &=\frac{2}{\sqrt\pi}\sum_\nu w_\nu e^{-k^2/(4t_\nu^2)}
 (T^z(t_\nu)\otimes T^y(t_\nu)\otimes T^x(t_\nu))f,\\
u &=M^{-1}\ell .
\end{aligned}
```
For Poisson the screening factor is one even at ``t=0``.
The load has an extra volume factor from test integration. The mass
solve removes it and yields nodal coefficients of the convolved field.

## From equations to execution

`poisson_load!` and `helmholtz_load!` assemble the load.
`project_load!` solves with the mass metric and the `apply_*` forms do
both. Nodal derivatives used for field analysis average adjacent traces
at shared Lobatto nodes.

For ``q`` auxiliary points and ``n`` nodes per axis, the three contractions
cost ``O(qn^4)``, compared with ``O(n^6)`` for a general dense action.
Factors occupy ``O(qn^2)`` per dense axis and working fields occupy
``O(n^3)``. These costs exclude factor construction, projection and
electronic iterations. The next chapter constructs the
[Gaussian factors](@ref "Constructing the Gaussian factors").
