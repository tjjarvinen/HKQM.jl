# Electronic structure theory

The projected kernel gives us a practical inverse of the shifted kinetic
operator. This chapter uses that inverse to solve for bound states of a
fixed Hamiltonian and then for the occupied orbitals of a self-consistent
one.

## Update a trial subspace

Write the Schrödinger equation as ``(T+V)\phi=E\phi``, with
``T=-a\Delta`` and ``a=\hbar^2/(2m)``. To update the occupied subspace as a whole, collect the trial states
as columns of a block ``C``. For an orthonormal block in the mass metric, the
Ritz matrix and residual are
```math
C^\dagger MC=I,\qquad
\Lambda=C^\dagger M H C,\qquad R=H C-C\Lambda .
```
The eigenvalues of ``\Lambda`` are the Ritz energies. Its eigenvectors
rotate the block into approximate eigenstates. The residual tests the
part of the Hamiltonian action outside the current block.

Choose a negative numerical shift ``\mu``. Adding and subtracting it
isolates the inverse discussed in [Green's functions](@ref green-functions).
```math
\begin{aligned}
(T-\mu)C &= C\Lambda-(V+\mu)C+R,\\
(T-\mu)^{-1}
 &=\frac{1}{4\pi a}\operatorname{Yukawa}_{\sqrt{-\mu/a}} .
\end{aligned}
```
Here the Yukawa notation denotes convolution with the positive screened
kernel followed by projection. The inverse in the algorithm is the
projected free-space operation. The residual update takes the step
```math
\widetilde C=C-\eta(T-\mu)^{-1}R
```
with damping ``\eta``. The direct integral update instead constructs
the target block by applying the inverse to ``C\Lambda-(V+\mu)C`` and
mixes it with the old block. Magnetic terms can enter the nonkinetic
action when retaining the field-free resolvent.

After each step restore metric orthonormality. A rank-deficient or
symmetry-restricted starting block can miss the intended occupied states.
Small residuals establish approximate solutions in the accessible block.
Binding and accuracy of the trial space require independent checks.

## Restricted Hartree–Fock

For closed shells, use one normalized spatial orbital for each pair of
electrons. In atomic units, write the one-electron Hamiltonian as ``h``.
For orbital ``\phi_j`` define the Coulomb and exchange operations by
```math
J_j v = \operatorname{Coulomb}(|\phi_j|^2)\,v,\qquad
K_j v = \phi_j\,\operatorname{Coulomb}(\phi_j^*v).
```
The Coulomb symbol here uses the positive ``1/R`` kernel. On the grid,
orbital products are projected to form sources. Resulting potentials
are multiplied back into the trial space with the active mass metric.

With ``J_{ij}=\langle\phi_i,J_j\phi_i\rangle_M`` and analogous
definitions for ``K_{ij}`` and ``h_{ii}``, the occupied equations use
```math
F=h+2\sum_j J_j-\sum_j K_j,\qquad
E_{\rm elec}=2\sum_i h_{ii}
 +\sum_{ij}(2J_{ij}-K_{ij}).
```
The Hartree term counts both spins, exchange acts between equal spins,
and the two-electron energy includes the pair-counting factor.
The potential depends on the block being solved for. One SCF strategy
rebuilds it at each residual sweep. A fixed-Fock strategy solves an
inner eigenproblem with the operator held fixed and rebuilds it in the
outer iteration. Exchange on the occupied block can reuse the result
for an unordered orbital pair by conjugation. Applying the operator to
an arbitrary state requires that state's own exchange pairs.

## Kohn–Sham DFT and the weak XC derivative

Kohn–Sham DFT uses the full Hartree action of the restricted number
density and replaces exchange and correlation with a density functional,
possibly including a specified fraction of exact exchange. Let ``B``
and ``D_d`` evaluate an orbital and its derivative at local quadrature
nodes. The density and its gradient there are
```math
\rho=2\sum_i |B\phi_i|^2,\qquad
\partial_d\rho=4\operatorname{Re}\sum_i (B\phi_i)^*D_d\phi_i,\qquad
\sigma=|\nabla\rho|^2 .
```
Libxc supplies the semilocal energy per electron, ``z_k``. The integrand
HKQM sums over quadrature is the energy per volume
``f(\rho,\sigma)=\rho z_k``. The Libxc quantities `vrho` and `vsigma`
give partial derivatives of this energy density. Varying the energy gives
```math
\delta E_{\rm xc}=\sum_{\rm elements}\sum_\gamma w_\gamma
 [ f_\rho\,\delta\rho+2f_\sigma\nabla\rho\cdot\nabla\delta\rho]_\gamma .
```
The density variation contributes a multiplication load. The gradient
variation can differentiate either orbital factor, giving two terms
that are adjoints of each other. Put ``g_d=2 f_\sigma\,\partial_d\rho``.
The element matrix is
```math
W_{\rm xc}=B^\dagger\operatorname{diag}(wf_\rho)B+
  \sum_d\left[D_d^\dagger\operatorname{diag}(wg_d)B+
  B^\dagger\operatorname{diag}(wg_d)D_d\right].
```
After assembly, ``V_{\rm xc}=M^{-1}W_{\rm xc}``. For one varied,
doubly occupied orbital and a real variation parameter, its energy
derivative is ``4\operatorname{Re}\langle\delta\phi,V_{\rm xc}\phi\rangle_M``.
The weak form uses only first spatial derivatives.

With Hartree potential ``v_{\rm H}`` and global exchange fraction
``\alpha``, the KS operator and electronic energy take the forms
```math
\begin{aligned}
F_{\rm KS} &= h + v_{\rm H} + V_{\rm xc} - \alpha \sum_j K_j,\\
E_{\rm elec} &= 2\sum_i h_{ii}
  +\tfrac12\int \rho v_{\rm H}\,d^3r
  + E_{\rm xc}-\alpha\sum_{ij}K_{ij}.
\end{aligned}
```
The Hartree factor of one half prevents double counting. LDA has no
density-gradient term, and pure GGAs have zero exact-exchange fraction.
HKQM's B3LYP uses Libxc's VWN-RPA variant with ``\alpha=0.20``.
Meta-GGAs need additional density variables and operator terms.
Range-separated hybrids need additional exchange kernels.

## Smooth the nuclear attraction

The Coulomb singularity enforces a cusp in an all-electron wave function.
A regularized potential trades the cusp for a short length scale that
polynomial elements can resolve. For charge ``Z`` and smoothing width
``c``, Gaussian and Harrison attractions are
```math
\begin{aligned}
V_{\rm G}(r)&=-Z\frac{\operatorname{erf}(r/c)}{r},\\
V_{\rm H}(r)&=V_{\rm G}(r)
 -\frac{Z}{3c\sqrt\pi}\big[e^{-(r/c)^2}+16e^{-4(r/c)^2}\big].
\end{aligned}
```
The Harrison correction cancels low radial error moments. It can use
an explicit width or an empirical width proportional to the cube root
of the specified energy scale divided by ``Z^5``. Gygi constructs a
smooth hydrogenic orbital with the same norm. With ``x=Zr`` its radial
shape is proportional to
```math
\exp[-x\operatorname{erf}(ax)+b\,e^{-a^2x^2}],
```
where normalization determines ``b`` and ``a`` controls sharpness.
Inverting the radial Schrödinger equation at energy ``-Z^2/2`` gives
the regularized potential. These models regularize nuclear attraction
and retain the explicitly treated electrons. Converging the grid for a
fixed regularization is separate from changing the smoothing toward
the point-nucleus limit. Molecular totals add point nuclear repulsion
to the electronic energy.
[Harrison et al.](https://doi.org/10.1063/1.1791051) ·
[Lehtola's study of the Gygi potential](https://doi.org/10.1021/acs.jctc.3c00530)

## Practical correspondence

The solver results retain the occupied block and settings for frozen
Fock or KS actions. Libxc evaluates in Float64. Differentiating the XC
operator for [magnetic response](@ref "Magnetic response theory")
requires its second derivatives. See [Electronic structure](@ref) and
[Numerical settings](@ref) for starting states and convergence checks.
