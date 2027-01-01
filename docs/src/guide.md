# Getting started

## Choose a grid

Each axis is divided into elements. The element width is the physical
distance between its boundaries. A local polynomial with `npoints` nodes
has degree `npoints - 1`. Lobatto neighbors share the coefficient at their
common endpoint, so two seven-node elements have 13 distinct nodes.

```julia
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

grid = ElementGridSymmetricBox(8u"bohr"; nelements=2, npoints=7)
size(grid)  # (13, 13, 13)
```

The box extends from −4 to +4 bohr on each axis. `ElementGridSymmetricBox`
takes the full side length. For nonuniform axes, specify the boundaries
and build each axis independently.

```julia
edges = ElementVector(-6u"bohr", -2u"bohr", 0u"bohr", 2u"bohr", 6u"bohr")
axis = ElementGridVectorLobatto(edges, 7)
nonuniform_grid = ElementGridArray(axis, axis, axis)
```

For molecular geometries, `generate_grid` builds a padded Lobatto box
around the atomic positions. The [Numerical settings](@ref) page describes
its controls. Legendre element grids also support Green's-function actions.
The electronic solvers require continuous Lobatto elements. The default
`mass_matrix=:exact` integrates basis products exactly, while `:lumped`
uses a diagonal approximation from nodal quadrature. See
[Galerkin discretization](@ref) for how the metric enters operator actions.

## Represent a state or field

Callbacks receive coordinate numbers in the grid's native unit. These grids
use bohr. A grid defined in ångströms instead passes numbers in ångströms.
A generic local energy callback can return a Unitful energy, or a number
interpreted in the operator's energy unit (hartree by default).

```julia
gaussian(x, y, z) = exp(-(x^2 + y^2 + z^2))
source = ScalarField(grid, gaussian; unit=u"bohr^-3")
state = QuantumState(grid, (x, y, z) -> exp(-(x^2 + y^2 + z^2) / 2))
normalize!(state)
overlap = braket(state, state)
coefficients = get_values(state)
state_grid = get_elementgrid(state)
```

A normalized orbital stores amplitudes in the numerical native coordinate
volume. For example, `electron_density(state)` on a bohr grid carries
bohr⁻³ and integrates to one. Field integration includes both the field and
volume units. Scalar fields support pointwise arithmetic. Vector fields
hold three components in Cartesian order and support component indexing.

```julia
integrated_source = integrate(source)
slope = gradient(source)
laplacian = divergence(slope)
vector = VectorField(slope[1], 2 * slope[2], slope[3])
```

`get_values` exposes the underlying arrays, and `normalize!` changes the
state in place. Copy coefficients that you want to keep. To transfer data
to an equivalent basis, use `QuantumState(newgrid, state)`,
`ScalarField(newgrid, source)` or `VectorField(newgrid, vector)`.
These copy paths require matching physical geometry, coordinate units,
element layout and mass metric. They do not interpolate between grids.
[Device transfer](@ref device-execution) uses the same conventions.

## Apply and compose operators

A product of sampled fields multiplies their nodal values. A local
operator integrates the product against the basis and uses the mass
metric to project it back into the trial space. With a sampled potential,
the operator evaluates the element interpolant at quadrature nodes.

```julia
energy_field = ScalarField(grid, (x, y, z) -> -3 * gaussian(x, y, z); unit=u"hartree")
samples = energy_field * ScalarField(state)
potential = LocalPotential(energy_field)
projected = potential * state
mean_potential = expectation(potential, state)

hamiltonian = HamiltonOperator(potential)
image = hamiltonian * state
twice_applied = (potential * potential) * state
```

The expectation uses the active mass metric and assumes a normalized
state. Operator products apply the rightmost operator first, with a
projection at each step. [Electronic structure](@ref) uses this same
Hamiltonian interface for eigensolves and SCF.

## Apply free-space Green operators

`apply_poisson` and `apply_helmholtz` convolve with the positive Coulomb
and Yukawa kernels. They produce solutions to the corresponding PDEs with
right-hand side scaled by 4π. The `solve_*` forms divide by 4π to solve
with the supplied right-hand side. Specify an inverse-length unit for the
screening wavenumber, or use a bare number in inverse native length.

```julia
k = 1.2u"bohr^-1"
coulomb = apply_poisson(source)
screened = apply_helmholtz(source, k)
pde_solution = solve_helmholtz(source, k)
```

Here all three outputs have inverse-length units. The kernel first assembles
a weak load, which represents test-function integrals. A mass solve produces
the nodal coefficients returned above. If you use the low-level mutating
load or application routines, allocate a separate destination array.
`project_load!` updates an assembled load in place.
