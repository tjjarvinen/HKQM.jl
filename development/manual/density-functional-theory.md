# Restricted density functional theory

`HKQM.QuantumSystem.dft` solves isolated, closed-shell systems with a positive
even electron count. It accepts a local Hamiltonian and an occupied seed block
or the same AtomsBase input and explicit Lobatto grid as the
[isolated electronic-structure solver](isolated-systems.md). Supply the charge
or electron count explicitly for ions. One-electron calculations use
`electronic_structure` with its fixed-Hamiltonian Schrödinger path.

```julia
using HKQM.QuantumSystem
pbe = XCFunctional(:gga_x_pbe, :gga_c_pbe)
pbe0 = XCFunctional(:hyb_gga_xc_pbeh)
result = dft(system; grid, nuclear_potential=Gygi(a=2.0), functional=pbe0,
             charge=0, initial=:gaussian, strategy=:orbital_residual,
             local_options=(; quadrature=8), xc_quadrature=8, verbosity=1)
```

Selectors include `:lda` (Slater exchange and VWN5), `:pbe`, `:blyp`,
`:bp86`, `:kt2`, `:pbe0` and `:b3lyp` (VWN-RPA). Use
`xc_metadata(pbe0)` for the canonical Libxc IDs, the XC derivatives available
in the loaded library, and the full-range exact-exchange fraction. The same
standard functional can also be selected by its canonical Libxc identifier.
Libxc's built-in hybrid semilocal coefficients are used as supplied.

Use `:nested_scf` for repeated eigensolves with the effective Hamiltonian
frozen at each outer step. For either strategy, `initial=:noninteracting`
uses the fixed one-electron Hamiltonian for initialization, and
`initial_orbitals` supplies Gaussian or user-generated trial states. The
localized solver requires a negative Helmholtz shift and checks final
occupied Ritz values against `exterior_energy` (zero by default). Read
`result.solver.status`, `converged`, `iterations` and `diagnostics.residual`
for termination and convergence. Verbosity zero suppresses progress output.

The electronic energy is the direct sum of kinetic, nuclear and additional
external potential, Hartree, semilocal XC, and scaled HF exchange energies.
With total electron density ``\rho = 2\sum_i |\psi_i|^2``, positive
Coulomb operator ``C``, positive HF exchange operator ``K`` and Libxc
fraction ``a_x``, the effective Hamiltonian and energy are

```math
F = h + C[\rho] + V_{xc}^{\mathrm{sl}} - a_x K,
\qquad
E_{\mathrm{el}} = 2\sum_i \langle \psi_i | h | \psi_i \rangle
    + \tfrac12 \langle \rho, C[\rho] \rangle + E_{xc}^{\mathrm{sl}} + a_x E_x^{\mathrm{HF}}.
```

The unscaled exchange energy is ``E_x^{\mathrm{HF}}=-\sum_{ij}K_{ij}``.
The solver's `energy.external` is the combined local potential contribution.
The isolated result also gives `energy.nuclear_attraction` and
`energy.additional_external` on its `solver`. The unscaled HF contribution
is `energy.unscaled_exchange` and its scaled value is `energy.exchange`.
Pure LDA/GGA skips HF exchange and reports `nothing` for the unscaled term.
The isolated result adds point nuclear repulsion to `electronic_energy`
to obtain `total_energy`. All energies and occupied Ritz values carry
hartree units. Nuclear smoothing changes electron attraction, while point
repulsion uses the fixed physical coordinates and nuclear charges.

## Fixed density and fixed orbitals

```julia
point = evaluate_xc(pbe, 0.30; sigma=0.10, derivatives=0:3)
cells = xc_density(orbitals; grid, quadrature=8)
sample = evaluate_xc(pbe, first(cells); derivatives=0:1)
energy = xc_energy(pbe, orbitals; grid, quadrature=8)
action = xc_operator(pbe, orbitals; grid, quadrature=8) * trial
```

The first call requires a Libxc build that advertises order three. The
default Libxc 7.0.0 artifact tested here supports orders zero through two.
A request beyond installed capability raises an error naming the affected
functional. An unsupported model such as `XCFunctional(:hyb_gga_xc_hse06)`
raises a range-separation diagnostic.

The density is total electron number per bohr³, including occupation two.
GGA uses `sigma = ∇ρ ⋅ ∇ρ` in bohr⁻⁸. Scalars and arrays of matching shape
are accepted, including equivalent Unitful inputs. `xc_density` returns one
record per element with physical coordinates, quadrature weights, density,
Cartesian gradient and sigma. To integrate already sampled numbers, use
`xc_energy(pbe; rho, sigma, weights)` with a weight per point in bohr³.

The pointwise fields `zk` (energy per electron) and `energy_density`
(`f = rho * zk`) are both available at order zero. The first through third
partials of `f(ρ,σ)` use Libxc's field names (`vrho`, `vsigma`, `v2rho2`,
`v2rhosigma`, `v2sigma2`, `v3rho3`, `v3rho2sigma`,
`v3rhosigma2`, `v3sigma3`). LDA sigma partials are identically zero.
These local partials describe the semilocal energy. The full fixed-block
hybrid Hamiltonian and electronic energy terms are available through
`kohn_sham_operator` and `dft_energy_components`, respectively.

## Weak operator and differentiation

Each element interpolates the orbitals and their Cartesian gradients at
Gauss–Legendre points. Density is built from orbital norms, and the same
quadrature defines the integrated energy and its variation. With interpolation
``B``, physical Cartesian derivative ``D_d``, volume weights ``w`` and
``g_d = 2 f_\sigma \partial_d \rho``, the weak action applies

```math
W = B^\dagger \operatorname{diag}(wf_\rho) B
    + \sum_d \left[D_d^\dagger \operatorname{diag}(wg_d) B
    + B^\dagger \operatorname{diag}(wg_d) D_d\right].
```

Element loads accumulate at shared degrees of freedom before the active
mass solve. Both metrics use the same Gauss–Legendre convention for XC.
An integer or a three-tuple selects quadrature nodes per element, with
counts at least as large as the number of local basis nodes. The default
per axis is `cld(3p+1, 2)` for polynomial degree `p`. The metric and
existing Hartree/HF projections follow the grid configuration. No strong-form
XC divergence or wall boundary condition is introduced.

```julia
using ForwardDiff, Unitful, UnitfulAtomic
ψ = first(orbitals)
state(t) = QuantumState(grid, (1+t) .* ψ.psi)
energy(t) = ustrip(u"hartree", xc_energy(pbe, state(t); grid))
response(t) = real(ustrip(u"hartree", braket(ψ, xc_operator(pbe, state(t); grid)*ψ)))

de = ForwardDiff.derivative(energy, 0.0)
dV = ForwardDiff.derivative(response, 0.0)
```

For a general real or complex orbital perturbation, the first energy
variation is ``4\operatorname{Re}\sum_i \delta c_i^\dagger M V_{xc} c_i``.
ForwardDiff includes the chain rules through the orbital density and GGA
sigma. An explicit order `m` with `n` dual layers requires `m+n ≤ 3`
and all of those derivative orders in the installed Libxc build. Raw `zk`
is primal. Use `energy_density` for AD. FP32 returns FP32 fields, FP64
returns FP64 fields, and compatible types such as BigFloat convert through
FP64 at the Libxc boundary. BigFloat results retain their type and have FP64
XC accuracy. Extreme conversions can underflow or overflow. Libxc's default
density and sigma thresholds are used, so higher-derivative checks should
use smooth positive densities away from the thresholds.

The adapter contracts analytic Libxc partials with each ForwardDiff
perturbation, following the same principle as the DFTK adapter. Recursion
through nested dual values keeps the evaluation in Libxc at the real
boundary. [DFTK adapter](https://github.com/JuliaMolSim/DFTK.jl/blob/master/src/DispatchFunctional.jl) ·
[Libxc manual](https://libxc.gitlab.io/manual/)

Deferred features include range-separated hybrids, meta-GGA, native or
custom functionals, nonlocal correlation, dispersion, double hybrids,
open shells, specialized low-density handling, fixed-grid SCF response
and its differentiation, magnetic response, and adaptive grids and
performance optimization.

See [Milestone 5 results](../reports/milestone5-results.md) for executable examples,
verification and independent reference data.

Use `kohn_sham_operator(result)` for the frozen generalized Kohn–Sham
operator of a returned block. The result records the resolved functional
identifiers, library configuration, XC batch and quadrature settings, and
the Hamiltonian. For a cross-method restart pass a compatible restricted
result through `initial_states` and select the new `functional` explicitly.
