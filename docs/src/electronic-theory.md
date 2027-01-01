# Electronic structure theory

## Residual updates and the occupied subspace

Write the numerical one-electron Hamiltonian as ``h=T+V`` with
``T=-a\Delta``, ``a=\hbar^2/(2m)>0``, and use the Galerkin representation of
each term. For a metric-orthonormal trial block ``C``, compute its
projected Ritz matrix ``\Lambda=C^\dagger MhC`` and residual
``R=hC-C\Lambda``. The default fixed-shift update is
```math
  \widetilde C=C-\eta(T-\mu)^{-1}R,\qquad
  (T-\mu)^{-1}R=\frac{1}{4\pi a}\operatorname{Yukawa}_{\sqrt{-\mu/a}}R
  \quad(\mu<0).
```
Here the Yukawa action is projected into the basis, ``\eta`` is the
damping, and metric orthonormalization restores ``C^\dagger MC=I``.
The separate integral form applies the same inverse to
``C\Lambda-(V+\mu)C``. Magnetic terms enter the nonkinetic action in this
identity. A block Ritz diagonalization gives orbital values and rotations.
The solver's numerical shift stays separate from the energies and the
exterior binding threshold, which is zero for a decaying field-free
potential. Intermediate Ritz values may be positive. The trial block
determines which symmetry sectors the iteration can reach. Test binding
and the final differential residual in addition to energy and subspace
stability. A small occupied residual alone gives no virtual spectrum.

Restricted SCF replaces ``h`` in the occupied residual by the
self-consistent Fock or Kohn–Sham action. The orbital-residual strategy
updates the orbitals using the current operator each sweep. The fixed-Fock
strategy uses an inner eigenproblem with a frozen operator and rebuilds it
as the outer occupied space changes. A frozen operator returned by
`fock_operator` or `kohn_sham_operator` can also be applied independently.

## Restricted Hartree–Fock

For spatial orbitals of unit metric norm, let ``J_j`` be multiplication
by the Coulomb potential of ``|\phi_j|^2``, and
``K_jv=\phi_j\,\operatorname{Coulomb}(\phi_j^*v)``. In atomic units
```math
 F=h+2\sum_j J_j-\sum_j K_j,\qquad
 E_{\rm elec}=2\sum_i h_{ii}
                +\sum_{ij}(2J_{ij}-K_{ij}).
```
Here ``J_{ij}=\langle\phi_i,J_j\phi_i\rangle_M`` and ``K_{ij}`` is
defined analogously. The one-electron terms count both spins, and the
two-electron expression includes the pair-counting factor. Poisson
applies to the projected density and to exchange pair densities. The
resulting potential or exchange pair is multiplied back into the trial
space with the active metric's projection. Occupied-block exchange can
reuse one Coulomb result for each unordered orbital pair, using conjugation
for the reversed pair. An arbitrary trial orbital needs its own pair
densities. At fixed spatial discretization an occupied exchange sweep has
quadratic pair count. The iteration cost also includes projection, local
operators, orthonormalization and the number of sweeps.

## Kohn–Sham DFT

The restricted density on element quadrature is ``\rho=2\sum_i
|B\phi_i|^2``, with derivative
``\partial_d\rho=4\operatorname{Re}\sum_i (B\phi_i)^*D_d\phi_i``
and ``\sigma=|\nabla\rho|^2``. Here ``B`` evaluates the basis,
``D_d`` evaluates its derivative and units in the following equations are
atomic. Libxc evaluates the semilocal energy per volume ``f(\rho,\sigma)``
and its partial derivatives. From
```math
 \delta E_{\rm xc}=\sum_{\rm elements}\sum_\gamma w_\gamma
 [ f_\rho\,\delta\rho+2f_\sigma\nabla\rho\cdot\nabla\delta\rho]_\gamma
```
and the derivative of the orbital products, the element load is
```math
 W_{\rm xc}=B^\dagger\operatorname{diag}(wf_\rho)B+
  \sum_d \left[D_d^\dagger\operatorname{diag}(wg_d)B+
  B^\dagger\operatorname{diag}(wg_d)D_d\right],\qquad
 g_d=2 f_\sigma\,\partial_d\rho .
```
Assemble before applying ``V_{\rm xc}=M^{-1}W_{\rm xc}``. For a real
variation parameter and one varied doubly occupied orbital, the first
variation is ``4\operatorname{Re}\langle\delta\phi,V_{\rm xc}\phi\rangle_M``.
The weak form uses first derivatives and avoids a strong-form divergence.

The Hartree action uses the projected total density. The KS energy adds
half the Hartree density–potential integral, the integrated semilocal
energy and, for a global hybrid, the fraction of restricted exact-exchange
energy specified by the functional. The corresponding operator adds
``V_{\rm xc}`` and subtracts that fraction of ``K``. LDA has ``g=0``.
Pure GGAs skip the exchange pair integrals. The B3LYP selector uses
Libxc's VWN-RPA variant with 20% full-range exchange. Libxc evaluates
in Float64, even for Float32 coefficient calculations. ForwardDiff
propagates tangents through its tabulated derivatives with one extra
derivative order, so first-order response of the XC operator requires
second derivatives. Meta-GGAs need additional density variables and
operator terms, and range-separated hybrids need other exchange kernels.

## External and nuclear potentials

A point Coulomb singularity induces a cusp that is difficult to represent
with smooth element polynomials. Resolved nuclear models supply a local
electron potential in hartree at positions in bohr. For nuclear charge
``Z`` and width ``c``, the Gaussian model is
``-Z\operatorname{erf}(r/c)/r``. Harrison adds
``-Z(e^{-(r/c)^2}+16e^{-4(r/c)^2})/(3c\sqrt\pi)`` to the Gaussian
model to cancel low radial error moments. Gygi constructs a normalized
smooth hydrogenic 1s orbital proportional to
``\exp[-x\operatorname{erf}(ax)+b e^{-a^2x^2}]``, ``x=Zr``,
and inverts its radial Schrödinger equation at ``-Z^2/2``.
A tighter grid resolves a chosen regularization more accurately.
Convergence to the point-nucleus model requires changing the smoothing
scale independently. Isolated molecular results add point nuclear
repulsion to the electronic energy. Custom local Hamiltonians can use
arbitrary fields without a molecular geometry or a nuclear energy term.
[Harrison et al.](https://doi.org/10.1063/1.1791051) ·
[Lehtola's study of the Gygi potential](https://doi.org/10.1021/acs.jctc.3c00530)
