# Electronic structure

## Solve a custom Hamiltonian

A local multiplier and the kinetic operator define the Hamiltonian. This
example uses an attractive Gaussian well and seeds the even ground-state
sector with a Cartesian Gaussian. The grid coordinates are in bohr and
the local potential returns hartree.

```julia
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

grid = ElementGridSymmetricBox(10u"bohr"; nelements=4, npoints=7)
well(x, y, z) = -5 * exp(-(0.5x^2 + 0.6y^2 + 0.7z^2))
hamiltonian = HamiltonOperator(LocalPotential(well))
initial_states = gaussian_orbitals(grid, (CartesianGaussian((0, 0, 0), 0.6),))

bound_controls = (; shift=-4.5, damping=0.7, residual_tol=5e-7,
                  energy_tol=nothing, subspace_tol=nothing, verbosity=0)
bound_state = eigensolve(hamiltonian, 1; grid, initial_states, bound_controls...)
isconverged(bound_state) || error("Eigensolve stopped with $(bound_state.status)")
only(orbital_energies(bound_state)), only(bound_state.diagnostics.differential_residuals)
```

The integer in `eigensolve` is the number of states. In
`rhf(hamiltonian, N; grid, ...)` and `dft(hamiltonian, N; grid, functional, ...)`
it is the electron count. Restricted SCF requires a positive even count,
with two electrons per spatial orbital. Choose a starting block that spans
the desired symmetry sectors. For a decaying field-free potential, bound
orbital energies are below the zero exterior threshold. The negative
`shift` controls the numerical inverse used to update the orbitals.
`damping` scales the update, and the tolerances determine when to stop.
See [Numerical settings](@ref) for convergence checks.

## Define an isolated molecule

HKQM accepts isolated geometries through AtomsBase. Here the nuclei
are separated by 1.4 bohr. We explicitly choose a grid that is finer near
the origin and initialize the bonding orbital with two in-phase Gaussians.

```julia
using AtomsBase: Atom, isolated_system

centers = ((0.0, 0.0, -0.7), (0.0, 0.0, 0.7))
molecule = isolated_system([Atom(:H, collect(center) .* u"bohr") for center in centers])

edges = ElementVector(-7u"bohr", -3u"bohr", -1u"bohr", 0u"bohr", 1u"bohr", 3u"bohr", 7u"bohr")
axis = ElementGridVectorLobatto(edges, 5)
molecular_grid = ElementGridArray(axis, axis, axis; tail_correction=true)
bonding = [CartesianGaussian(center, 0.5) for center in centers]
bonding_states = gaussian_orbitals(molecular_grid, (bonding,))
```

Each entry passed to `gaussian_orbitals` is a Gaussian or a sum of Gaussian
terms for one orbital. The constructor orthonormalizes the block. You can
also pass your own compatible `QuantumState` objects. For molecular SCF,
omitting `grid` uses `generate_grid` with optional `grid_options`.
Default seeds cover one occupied molecular orbital and atomic blocks of
one, two or five spatial orbitals. Supply states for other blocks. Results
on compatible grids can supply the next starting block. Explicit guesses
and molecular defaults start directly in SCF. With a custom Hamiltonian
and generated guesses, SCF defaults to solving the noninteracting problem
first. Select the preparation explicitly with `initialization=:direct`
or `:noninteracting`.

The isolated wrappers infer a neutral electron count from the nuclear
charges. An integer `charge` changes the count to ΣZ − charge. An explicit
`electron_count` alone can select a reduced-electron model and must agree
with the inferred count if a charge is also given. One electron can be
solved without SCF using the isolated `electronic_structure` interface.
Odd multi-electron occupations and periodic geometries are outside the
supported scope.

### Choose a nuclear model

- `GaussianNucleus(c=...)` uses a Gaussian charge distribution of width `c`.
- `Harrison(c=...)` adds short-range terms to cancel low radial error
  moments. Alternatively, `Harrison(accuracy=...)` uses a per-nucleus empirical
  energy scale to select a width based on the nuclear charge.
- `Gygi(a=...)` uses the potential of a smoothed, norm-conserving hydrogenic
  orbital. Increasing the dimensionless sharpness `a` reduces the smoothing.

These are regularizations of nuclear attraction with no core removal.
Narrower smoothing needs finer spatial resolution. First converge the
grid for the chosen model, then vary the smoothing to assess point-nucleus
accuracy. The Harrison accuracy parameter does not certify molecular error.

## Run RHF and restart with DFT

Use the H₂ geometry and seed above. DFT requires a functional, here the
full-range global hybrid B3LYP. The converged HF occupied block seeds DFT.

```julia
settings = (; grid=molecular_grid, nuclear_potential=Harrison(c=0.4u"bohr"),
            shift=-0.8, damping=0.7, residual_tol=2e-5,
            energy_tol=nothing, subspace_tol=nothing, verbosity=0,
            local_options=(; quadrature=8))

hf = rhf(molecule; initial_states=bonding_states, settings...)
isconverged(hf) || error("RHF stopped with $(solver_result(hf).status)")
ks = dft(molecule; initial_states=hf, functional=:b3lyp, xc_quadrature=8, settings...)
isconverged(ks) || error("B3LYP stopped with $(solver_result(ks).status)")
```

## Inspect energies, states and densities

A Ritz orbital energy is an eigenvalue of the converged one-particle
operator. The electronic energy accounts for interactions with their
proper counting factors. The molecular total adds the point nuclear
repulsion, here 1/1.4 hartree. A custom Hamiltonian has no molecular
repulsion term.

```julia
solver = solver_result(ks)
convergence = (; solver.status, solver.diagnostics.residual)
energies = (; orbital=orbital_energies(ks), electronic=electronic_energy(ks),
            molecular=total_energy(ks))
components = solver.energy
density = electron_density(ks)
number = integrate(density)
charge = integrate(charge_density(ks))
```

The number integral is approximately two. The charge integral carries the
negative electron charge. Inspect the metric overlap of the states and
apply the frozen KS operator to compatible orbitals. The corresponding
RHF result also records energy components and supports `fock_operator`.

```julia
orbital = only(get_states(ks))
overlap = braket(orbital, orbital)
frozen_ks = kohn_sham_operator(ks)
expectation_ks = expectation(frozen_ks, orbital)
```

The frozen operator uses the recorded occupied block and settings. A result
can meet solver tolerances while its energies or densities still change
with box size, basis resolution or nuclear smoothing.
