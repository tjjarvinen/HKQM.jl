# Restricted Hartree–Fock in an external potential

`HKQM.QuantumSystem` solves closed-shell RHF for a positive even number
of electrons. The spatial orbitals are doubly occupied and orthonormal in the
active Lobatto mass metric. The external potential can be a real callable or a
real numerical `ScalarField`. The finite source box and natural
outer-boundary treatment are inherited from the [bound-state solver](bound-states.md).
Use a box large enough for the occupied orbitals to decay near its edges.

```julia
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

grid = ElementGridSymmetricBox(12.0u"bohr", 2, 6; mass_matrix=:exact)
V = LocalPotential((x,y,z) -> -6exp(-(0.25x^2 + 0.7y^2 + 0.9z^2)))
h = HamiltonOperator(V)
result = rhf(h, 2; grid, shift=-4, damping=0.7, verbosity=0)
result.status
result.energy
result.diagnostics.residual
```

A callable receives stripped native coordinates. Numeric potential values
default to hartree. A Unitful callable may return an energy in another unit.
For a numerical field, use `HamiltonOperator(ScalarField(grid, values;
unit=u"hartree"))`. For dimensionless grids, RHF interprets native lengths as
bohr. Use `exterior_energy` for the final binding check when a potential tends
to an energy other than zero.

The integer form first calls `eigensolve` on the one-electron Hamiltonian.
Its deterministic defaults use a localized Gaussian envelope with width
`seed_width` times each axis length, multiplied by distinct monomials in
increasing total degree. Pass `initial_states` to start from a compatible state block or result.
Use `initialization=:noninteracting` and `initialization_options` to prepare
those seeds in the one-electron Hamiltonian first. Candidate states depend on the starting subspace. An unsuccessful
initialization raises an error with the eigensolver status. The explicit form
accepts one state, a collection of states, or a previous `result.occupied`.
It copies the input and orthonormalizes ordinary state collections.

## Operators and energy

For the orbital density `d = sum(B(conj(ψᵢ), ψᵢ))`, `density_operator(occupied)`
returns `d` and the electron number density is `2d`. The coefficients
integrate over native coordinate volume. `electron_density(occupied)` returns `2d` with inverse volume units.
`charge_density(occupied)` multiplies this electron density by the signed
electron charge. `coulomb_operator(occupied)` is
multiplication by the **positive** Poisson potential `C[d]`, converted to
hartree. Call `projected_product(a,b; conjugate_left=true)` for a projected pair
density. The single-state and pair forms of `density_operator` and `ketbra`
continue to return pointwise samples.

The exact mass metric uses element-local Gauss–Legendre quadrature and one
mass projection for each product. The default rule integrates the weak
product of three degree-`p` represented polynomials exactly. The lumped
metric uses nodal products and its diagonal bracket. The `quadrature` option
on RHF and its two-electron operators controls product quadrature. Set
external potential quadrature independently through `LocalPotential`. Both
mass styles use the grid's configured auxiliary rule and tail policy. The
positive Poisson action includes its Coulomb normalization.

`fock_operator(result)` uses the recorded Hamiltonian and settings.
`fock_operator(h, occupied)` and `exchange_operator(occupied)` copy and bind the
occupied states and apply to arbitrary compatible trial states using `F*trial`
or `K*trial`. A fixed Fock operator also copies a numerical external field.
Callable potentials must remain static. In a Fock action the repulsive
contribution is `2J - K`. When the source block is the occupied block itself,
the RHF solver uses each unordered exchange pair once. Workspaces belong to
their operator and are reused sequentially. `fock_matrix(occupied,h)` returns
only the occupied projection. `hf_energy_components(h,occupied)` gives the
kinetic, external, Hartree, exchange, total and trace energies in hartree.
There is no classical-source term.

## Solver controls

- `:orbital_residual` takes one damped, fixed-negative-shift Helmholtz step
  for each orbital against the current occupied-subspace Fock residual.
  A positive intermediate Ritz value is allowed.
- `:nested_scf` calls the Milestone 2 block eigensolver on each frozen Fock
  operator. Set its independent controls through `inner_options`. The
  inner solve uses residual updates. By default an inner iteration limit
  terminates the outer solve with `:inner_failure`. Set
  `allow_inexact_inner=true` to continue with available inner approximations.
  Binding is judged on the final outer solution relative to `exterior_energy`.

Both require the change in electronic energy, sine of the largest occupied
principal angle, and active-metric block norm of the current Fock residual
to meet their enabled tolerances. `nothing` disables the corresponding
criterion. The canonical residuals reported at termination refer to the
returned occupied block. At `maxiter=0`, the result describes the supplied
approximation. Disabled energy and subspace checks permit convergence on the
first observation if the residual and binding criteria hold. The solver
also checks the electron number and orthonormality. Use `verbosity=0` for
silent diagnostics, `1` for a sweep summary, and `2` for detailed diagnostics.

The solver uses Float32 or Float64 small-matrix eigendecomposition, including
their complex coefficient types. Grid, kernel and external potential types
participate in promotion. Use precision-appropriate residual thresholds.
`rhf_accuracy(h, occupied, left, right)` measures Fock Hermiticity, exchange
block-action parity, the energy trace error and the integrated electron count.
All results refer to the configured discrete model.

See the [Milestone 3 results](../reports/milestone3-results.md) for the comparison of both
strategies, both mass styles and the same exact functional evaluated on the
transferred lumped solution. See [isolated systems](isolated-systems.md), [magnetic calculations](../../docs/src/magnetic-calculations.md),
and the [GPU guide](gpu-electronic-structure.md) for additional entry points.
