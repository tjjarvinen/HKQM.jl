# Grids, fields and solver workflow

Import `HKQM.HelmholtzKernel` and `HKQM.QuantumSystem` for the Galerkin
implementation. The pre-Galerkin names at the top level, including
`HKQM.QuantumState` and `HKQM.scf`, continue to identify the legacy
implementation. Import plotting and export functions explicitly from
`HKQM` alongside the two modern modules.

## Grid and storage

```julia
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

grid = ElementGridSymmetricBox(Float32, 12u"bohr";
                               nelements=(2, 2, 3), npoints=5)
positions = [(2, 3, 0), (2, 3, 1.4)]
auto = generate_grid(positions; resolution=:low, padding=:medium,
                     npoints=5, number_type=Float32)
s = QuantumState(grid, (x,y,z) -> exp(-(x*x+y*y+z*z)/4))
```

The symmetric box side length is measured across the whole box. A 12 bohr
box spans −6 to +6 bohr. Each element has `npoints` local nodes and a
polynomial of degree `npoints - 1`. Lobatto neighbors share endpoints.
An axis with eight nine-node elements has 65 unique nodes. Construct the
axes individually with `ElementGridVectorLobatto` and `ElementVector` for
off-origin boxes, nonuniform edges and different node counts in each
element. Exact Galerkin mass is the default. Set `mass_matrix=:lumped` to
choose the diagonal Lobatto approximation.

`generate_grid` accepts an isolated AtomsBase system or a collection of
Cartesian positions. Numeric positions and length options are in bohr.
Unitful lengths are converted to bohr. The supplied geometry keeps its
original position. Resolution presets `:low`, `:medium` and `:high`
target maximum widths of 4, 3 and 2 bohr, respectively, and use nine local
nodes by default. Padding presets extend each side independently by 4, 6
and 8 bohr. Both presets default to `:medium`. Override the width with
`target_width` and the node count with `npoints`. Width and padding
accept individual lengths or three-axis tuples. Check convergence with
respect to box, element width and local degree for the Hamiltonian in use.

`Float32` or `Float64` chooses the coordinate and default numerical
factor type. `array_type=Array` chooses the CPU. Set it to `ROCArray` or
`CuArray` after loading the corresponding vendor package. Storage-only
conversion transfers existing factors via `ElementGridArray(grid;
array_type=ROCArray)`; the inverse uses `array_type=Array`. A number
type conversion such as `ElementGridArray(Float64, grid)` rebuilds the
numerical factors. Segmented auxiliary rules are regenerated at the
requested precision. Explicitly supplied nodes and weights retain only
the accuracy of their input values.

Convert a state with `QuantumState(newgrid,s)`, or a field with
`ScalarField(newgrid,f)`, `VectorField(newgrid,v)` or
`CurrentField(newgrid,j)`. These copy coefficients between equivalent
grids. Geometry, units, element layout and mass metric must match.
`similar(grid[,T])` allocates a raw coefficient array on the selected
storage. `similar(state[,T])` returns a new state with uninitialized
coefficients.

## Solve and inspect

```julia
v = LocalPotential((x,y,z) -> -6f0*exp(-(.25f0*x*x+.7f0*y*y+.9f0*z*z)))
H = HamiltonOperator(v)
settings = (; shift=-4, damping=.7, maxiter=300, residual_tol=1f-4,
             energy_tol=nothing, subspace_tol=nothing, verbosity=0)

candidate = eigensolve(H, 1; grid, initial_states=s, settings...)
hf = rhf(H, 2; grid, initial_states=candidate, settings...)
ks = dft(H, 2; grid, initial_states=hf, functional=:pbe, settings...)
F = fock_operator(hf)
K = kohn_sham_operator(ks)
orbitals = get_states(ks)
orbital_energies(ks), electronic_energy(ks), total_energy(ks), isconverged(ks)
```

The integer argument is the number of candidates for `eigensolve` and
the number of electrons for restricted SCF. The positional state-block
forms also work. For a count with generated seeds, restricted SCF first
solves the noninteracting problem. Explicit states and result restarts
start SCF directly by default, as do the isolated-system wrappers. Use
`initialization=:noninteracting` to prepare a supplied block, or
`initialization=:direct` to start SCF immediately with generated seeds.
The returned status and residuals describe the last computed block,
including for a restart from an approximation. Frozen operators use
that block and the recorded settings. Inspect convergence via
`isconverged` and the result diagnostics. For a storage transfer use
`get_states(result, newgrid)`, then supply the target Hamiltonian and
functional separately.

For an isolated AtomsBase geometry use
`rhf(system; nuclear_potential=Gygi(a=2.0))` or specify `grid`
explicitly. `grid_options=(;padding=:high,resolution=:low)` configures
the automatically generated grid. The atomic wrappers require a physical
nuclear model, and DFT requires a functional. Nuclear repulsion is
added once to `total_energy` for atomic results. Use `solver_result`
to inspect the wrapped result. A one-particle spectrum exposes orbital
energies. Single-electron atomic calculations expose their electronic
energy through the isolated result.

The numerical method and meanings of residual controls are described in the
[bound-state](../manual/bound-states.md), [RHF](../manual/hartree-fock.md) and
[DFT](../manual/density-functional-theory.md) guides.

## Densities, derivatives and integrals

```julia
rho = electron_density(ks)
q = charge_density(ks)
g = gradient(rho)
laplacian_density = divergence(g)
curl_g = curl(g)
N = integrate(rho)
observable = expectation(position_operator(grid, 1), ks)
```

The normalized state coefficients are numerical in the native coordinate
volume. Number density has inverse native volume units, so its physical
volume integral is the electron count. Restricted spatial orbitals contribute
two electrons each. A state contributes one. The public exact-mass density
uses projected orbital products. The `density_operator(occupied)` helper
continues to return the spatial orbital sum used by mean-field algorithms,
and its state and pair overloads return nodal products. The charge field
multiplies the number density by the negative electron charge. A
dimensionless grid produces density per numerical coordinate volume.

Field derivatives differentiate element polynomials and average derivative
traces at shared nodes. The resulting fields serve nodal analysis and may
show boundary and trace effects. The wave-function kinetic operator uses
a weak stiffness form. `expectation` assumes normalized states and uses
the active mass bracket. On a restricted result it sums additive one-electron
expectations with the occupations.

## Migration reference

| Earlier modern API | Milestone 8 API |
|---|---|
| `ElementGridSymmetricBox(T,L,ne,ng)` | Keyword form `ElementGridSymmetricBox(T,L;nelements=ne,npoints=ng)`. Positional form remains available. |
| Implicit lumped Lobatto metric | Default exact mass. Request `mass_matrix=:lumped` for the former diagonal metric. |
| `ScalarOperator(grid,values;unit)` used as data | `ScalarField(grid,values;unit)`. `ScalarOperator` now applies projected multiplication. |
| `LocalPotential(f;unit=NoUnits)` | `ScalarOperator(f)` for a dimensionless multiplier. |
| `VectorOperator` holding field samples | `VectorField` for sampled components. `VectorOperator` composes actual operators. |
| `apply_poisson!(load,f,grid)`, `apply_helmholtz!(load,f,grid,k)` | `poisson_load!(load,grid,f)`, `helmholtz_load!(load,grid,f,k)`. The new `apply_*!` grid forms also project. |
| `initial_orbitals` or `seeds` | `initial_states`. Both aliases remain accepted on the paths that used them. |
| `initial=:gaussian` or `initial=:noninteracting` | The preparation is `initialization=:direct` or `:noninteracting`. |
| `overlap_tol` | `subspace_tol`. Supplying both names is an error. |
| `charge_density(occupied)` for the spatial orbital sum | It now includes occupations and inverse-volume units. Use `density_operator` for the internal spatial sum. |
| `azimuthal_current` raw numerical array | Now returns a physical `ScalarField`. Use `get_values` to access its coefficients. |
| Include the plotting or VTK example to define helpers | Load any Makie backend for plots. Use core `export_vtk` for binary rectilinear files. |
