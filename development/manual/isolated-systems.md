# Isolated electronic structure

Use an AtomsBase system, a three-dimensional Lobatto grid, and an explicit
nuclear model. HKQM reads the public position, atomic-number and periodicity
accessors. Positions must carry length units. All axes must be isolated, and
physical nuclei must have distinct positions strictly inside the box. Grid
geometry stays in its supplied frame. Allow enough padding that the occupied
density is small in the outer elements.

`electronic_structure(system; grid, nuclear_potential, ...)` dispatches a one-electron
problem to the bound-state solver and a positive even electron count to restricted
Hartree–Fock. `rhf(system; ...)` requires a closed shell. Pass a signed integer
`charge` in elementary charge units, with cations positive. Neutral systems
are the default. The nuclear charges are the atomic numbers, and the neutral
count is their sum. An explicit `electron_count` supplied alone selects the
treated occupation and is labeled `:explicit_electron_count` when it differs
from the neutral count. If both keywords are supplied, they must agree with
`sum(Z) - charge`. Odd counts above one, periodicity and ghost centers are
unsupported. Classical partial charges are ignored.

For closed shells, the [restricted DFT solver](density-functional-theory.md)
accepts the same grids, nuclear models, sources and initial orbital blocks.

## Examples

Run `julia --project development/examples/isolated-electronic-structure.jl` from the package
root for standalone H and H₂ calculations with explicit nonuniform grids and
Gaussian trial orbitals.
Here is the H₂ calculation.

```julia
using AtomsBase, HKQM.HelmholtzKernel, HKQM.QuantumSystem, Unitful, UnitfulAtomic

bounds = [-7., -3., -1., 0., 1., 3., 7.] .* u"bohr"
axis = ElementGridVectorLobatto(ElementVector(bounds...),5)
grid = ElementGridArray(axis,axis,axis;mass_matrix=:exact,tail_correction=true)
centers = ((0.,0.,-.7),(0.,0.,.7))
h2 = isolated_system([Atom(:H,collect(r).*u"bohr") for r in centers])
bonding = gaussian_orbitals(grid,(map(r -> CartesianGaussian(r,.5),centers),))
v = NuclearPotential(h2,Harrison(c=.4u"bohr"))
result = rhf(h2;grid,nuclear_potential=v,charge=0,initial_orbitals=bonding,
             local_options=(;quadrature=8),shift=-.8,damping=.7,
             residual_tol=2e-5,energy_tol=nothing,subspace_tol=nothing,verbosity=0)
@show result.solver.status result.electronic_energy result.nuclear_repulsion result.total_energy
```

For one electron, supply a single trial state and the same grid controls.

```julia
h = isolated_system([Atom(:H,zeros(3).*u"bohr")])
seed = gaussian_orbitals(grid,(CartesianGaussian((0.,0.,0.),.5),))
result = electronic_structure(h;grid,nuclear_potential=Gygi(a=2.),charge=0,
                              initial_orbitals=seed,shift=-.7,damping=.7,
                              residual_tol=2e-5,verbosity=0)
```

The wrapper carries `configuration`, `nuclear_potential`, and the underlying
`solver` result with iterations, status, residuals, orbital energies and
history. For one electron the electronic energy is its ground-state Ritz
energy. For RHF it is the existing energy decomposition with kinetic,
external, spin-weighted Hartree and exchange terms. The total energy adds
point nuclear repulsion once, `$E_{nn}=\sum_{A<B} Z_A Z_B/R_{AB}$`. At the H₂
geometry above `nuclear_repulsion` is 0.7142857143 hartree. Atom energies have
zero nuclear repulsion. Sample energies and numerical settings are recorded
in the [Milestone 4 results](../reports/milestone4-results.md). The standalone example
returned −0.4999680 hartree for H and −1.1317612 hartree total for H₂
(−1.8460469 hartree electronic). Both solvers reported `:converged`.

## Nuclear models and signed sources

A resolved `NuclearPotential` sums electron potential energies (hartree)
over the physical nuclei. Evaluate it at three bohr coordinates or three
Unitful lengths. `v.nuclei` preserves the index, chemical atomic number,
bohr center and resolved radial coefficients. Supply complete model
specifications in `by_element=Dict(Z=>model)` or `by_atom=Dict(i=>model)`;
the atom setting wins over the element setting, which wins over the
common specification. The keys must identify elements or atoms present
in the geometry.

- `Harrison(c=.26u"bohr")` uses `$V=-Zu(x)/c$`, with `$x=r/c$` and
  `$u(x)=\operatorname{erf}(x)/x+(e^{-x^2}+16e^{-4x^2})/(3\sqrt{\pi})$`.
  The first three radial error moments cancel.
  `Harrison(accuracy=1e-4)` instead selects
  `$c=(\epsilon/(0.00435 Z^5))^{1/3}$` with a **per-nucleus** empirical
  scale `$\epsilon$` in hartree. This choice changes the Hamiltonian and
  supplies an empirical smoothing scale only.
- `Gygi(a=2.)` determines a negative signed-log coefficient `$b$` by
  normalizing `$\phi_Z=Z^{3/2}\exp(h(Zr))/\sqrt{\pi}$`, with
  `$h(x)=-x\operatorname{erf}(ax)+b\exp(-a^2x^2)$`. Inverting the radial
  Schrödinger equation gives
  `$V_Z/Z^2=-1/2+h'(x)/x+(h''(x)+h'(x)^2)/2$`. For a hydrogenic atom,
  `gygi_orbital(v.nuclei[1],x,y,z)` gives the normalized smooth 1s orbital,
  with continuum energy `$-Z^2/2$`. Increasing `a` sharpens the potential,
  with nominal length `1/(a*Z)` bohr.
- `GaussianNucleus(c=.2)` uses `$-Z\operatorname{erf}(r/c)/r$`. The
  width `c` is in bohr and corresponds to exponent `1/c^2` and standard
  deviation `c/sqrt(2)`. Its finite-width error differs from Harrison's.

`GaussianSource(center,q;c)` uses the same Gaussian formula with arbitrary
signed charge `q` in elementary charge units and a center independent of the
nuclei. `gaussian_charge_density(source,x,y,z)` returns signed charge per
bohr cubed. A negative source charge repels electrons.

```julia
screen = GaussianSource((.15,0.,.2),-.1;alpha=9.)
bias(x,y,z) = .02exp(-(x*x+y*y+z*z))
op = LocalPotential(local_fields(v,screen,bias);quadrature=12)
```

The specialized fields receive bohr under `LocalPotential`. Ordinary callable
components such as `bias` receive stripped **native grid** coordinates and
return hartree numbers or Unitful energies. The solver wrappers accept
`sources=(screen,)` and `extra_potential=bias` for the same composition.
Extra sources only affect the electrons. For a source-only energy, apply its
local operator with the calculation's quadrature, take the expectation in
each occupied orbital and multiply the sum by the spatial occupation.
A static Gaussian charge combined
with an explicit electron-count override provides electrostatic screening.
Frozen-core exchange, orthogonality and core response require further modeling.

Exact mass uses direct evaluation of the callable at per-element Gauss–Legendre
quadrature points. The lumped path evaluates at shared Lobatto nodes. Wrapping
sampled coefficients in `ScalarField` instead selects polynomial
interpolation in the exact path. Select exact or lumped on the grid and
control local quadrature via `local_options=(;quadrature=...)`.
Energy and residual evaluations share the resulting operator.

Use Float32 geometry, parameters and a Float32 grid for an FP32 solution.
Point-evaluation routines also support BigFloat and spatial forward-mode
derivatives at smooth centers. The current bound-state and RHF eigensolvers
use Float32 or Float64, with matching complex coefficient types where supported.
The normalization root is computed when resolving the potential. The supported
`a` interval is 0.125 through 10,000, and a failed root reports an error.
Large `a` can still require a much finer basis.

## Initial orbitals and solver controls

A `CartesianGaussian` takes an orbital exponent in inverse bohr squared and
Cartesian powers `angular=(lx,ly,lz)`. Supply one function or a sum of
functions per occupied orbital to `gaussian_orbitals`. The helper samples
each combination on the grid and orthonormalizes the block with the active
metric. Duplicate or unresolved functions can cause rank loss.

The small built-in guess covers one occupied orbital, two radial s functions
on a single atom, or two radial s functions plus all three p functions on one
atom. For the latter, the built-in core, outer s and p exponents are
`Z^2/2`, `Z^2/16` and `Z^2/24`. Molecular jobs with several occupied orbitals
need an explicit block. Include bonding combinations and independent core
and valence functions. The benchmark driver records its full water block.
For RHF, `initial=:noninteracting` first optimizes the supplied or built-in
Gaussian block in the external potential alone. `initialization_options`
controls that eigensolve. The default `:gaussian` starts RHF directly. Pass
`strategy=:nested_scf` for the alternate RHF solver, or use the default
`:orbital_residual`. The residual solvers accept negative preconditioner
`shift`, damping, convergence criteria and `verbosity=0` for quiet operation.

## Harrison migration

Replace the former modern `nuclear_potential_harrison_approximation(grid,system)`
with `LocalPotential(NuclearPotential(system,Harrison(;c)))`. The old
grid/system implementation used an artificial offset at the center, an
incorrect width scale and a repulsive default sign. The legacy grid/position/
element-symbol wrapper remains for the old magnetic example and delegates to
the new attractive radial implementation. If reproducing a historical width,
pass that width explicitly via `c`. When only an old HKQM `precision` setting
is known, the former numerical width was
`cbrt(0.00435 * precision / Z^5)` bohr. Published comparisons should use the
width and sign of the physical Hamiltonian in the source.

## Automatic grids and custom radial models

Omit the grid to use the automatic isolated box. Grid settings can be passed
as a named tuple, for example `rhf(system; nuclear_potential=Gygi(a=2.0),
grid_options=(;padding=:high,resolution=:low))`. The presets govern box
padding and maximum element width independently. A nuclear model is required
for the AtomsBase wrappers. A generic `HamiltonOperator` needs only the
potential and the requested state or electron count.

For a custom radial model, subtype `NuclearModel` and extend
`HKQM.QuantumSystem.radial_energy(model, Z, r²)`. This method receives the
positive atomic number and squared radius in bohr² and returns signed
numerical hartree. For element-specific setup, extend
`resolve_radial(model, Z, cache)` to return a prepared radial value with its
own `radial_energy` method. Keep the resolved value immutable and evaluate
it at the input numeric precision where practical. The stock models use the
same radial interface. Nuclear repulsion continues to use the actual point
charges and positions.
