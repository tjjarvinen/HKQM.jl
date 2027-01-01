# Isolated bound states

Use `HKQM.HelmholtzKernel` for the grid and `HKQM.QuantumSystem` for
states and operators. The solver takes one initial state per requested
candidate and leaves the supplied state arrays untouched.

```julia
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

grid = ElementGridSymmetricBox(16u"bohr", 4, 7; mass_matrix=:exact)
V = LocalPotential((x,y,z) -> -4exp(-(x*x+y*y+z*z)/3))
H = HamiltonOperator(V)
s = QuantumState(grid, (x,y,z) -> exp(-(x*x+y*y+z*z)/2))
p = QuantumState(grid, (x,y,z) -> x*exp(-(x*x+y*y+z*z)/2))

result = eigensolve(H, 2; grid, initial_states=[s,p], shift=-1.5u"hartree", damping=0.65,
                    rotation=:final, verbosity=0)
orbital_energies(result)
get_states(result)
result.status
result.diagnostics
result.history
```

The example uses a localized attractive potential with zero asymptotic
energy. Initial states determine the accessible subspace. Reflection
symmetries of the Cartesian discretization may keep a state in a particular
sector. Include a complete group of trial functions when targeting a
degenerate multiplet and use principal angles or overlap singular values
to compare its subspace. The trial states and the iteration arithmetic
determine the returned subspace. For degenerate eigenvalues the individual
canonical orbitals can depend on the trial block and roundoff. Ritz
energies are sorted within the returned block. The returned status
distinguishes positive candidates and exhausted solves from successful
bound-state convergence.

## Operators and units

`LocalPotential(f)` calls `f(x,y,z)` with stripped coordinates in the
grid's length unit. The default potential unit is hartree. Return a
quantity for explicit units, or supply `unit` when returning stripped
values. A dimensionless spatial grid uses bohr for the solver's kinetic
coefficient. Use `coordinate_unit` when a callable expects a particular unit. For a
callable written in bohr and a grid in Å use

```julia
V = LocalPotential((x,y,z) -> -4exp(-(x*x+y*y+z*z)/3); coordinate_unit=u"bohr")
```

A `ScalarField` stores nodal data. Its multiplication is pointwise.
`ScalarOperator` constructs a projected multiplier from either a callable
or sampled data. `LocalPotential` is the energy-valued constructor.

```julia
a = ScalarField(grid, (x,y,z) -> x^2; unit=u"hartree")
b = ScalarField(grid, (x,y,z) -> x+y)
A, B = ScalarOperator(a), ScalarOperator(b)
sequential = (A * B) * s
projected_nodal_product = ScalarOperator(a * b) * s
direct_callable_product = LocalPotential((x,y,z) -> x^2*(x+y)) * s
braket(s, A*B, p) ≈ braket((A*B)'*s, p)
```

On an exact metric, `M⁻¹ Lₐ M⁻¹ Lᵦ`, `M⁻¹ Lₐᵦ` using
interpolated nodal products, and projection of the direct callable can
differ. They coincide on lumped nodal evaluation when the callable and
fields agree at the nodes. An adjoint conjugates a multiplier and reverses
the order of composed operators. General custom operators can implement
`AbstractOperator{1}` and state application, with the adjoint taken in the
active metric.

Lumped mass multiplies nodal values. Exact mass
interpolates the state and a numerical potential on each element, forms the
weighted product, scatters the projected load and applies one separable mass
inverse. A callable is evaluated at the extended quadrature points. The
default Gauss–Legendre count per axis is `cld(3p+1, 2)` for degree `p`.
Set `quadrature` to an integer or a tuple of three counts. Discontinuous
interfaces may need more quadrature or a different element layout. In-place
application uses `apply_potential!(out, V, grid, source, workspace)` with
`LocalPotentialWorkspace(V, grid, source)`. The workspace requires distinct
input, output and projection arrays. `batch_size` controls the number of
element lanes, and `max_workspace_bytes` bounds their numeric buffers and
the axis interpolation maps. The full-grid projection buffer is separate
and can be shared using the `projection` keyword. Batch scattering is serial
and deterministic.

`braket(u,v)`, `norm(u)`, `normalize!` and `orthonormalize!` use the
grid's exact or lumped metric. The coordinate volume is numerically expressed
in the native length unit and the returned bracket carries the product of
the coefficient units. A normalized `QuantumState` is stored with stripped
coefficients and no coefficient unit. The scalar field integral keeps
quadrature weights. Grid compatibility includes the native units, axis
basis, element layout and mass style. State addition also converts
compatible coefficient units.

The free-particle operator assembles the Lobatto stiffness from physical
element derivatives. Its coefficient is ħ²/(2m), with electron mass by
default. `kinetic_expectation` integrates the element gradients independently
with the matching transverse mass metric. The stiffness uses the natural
finite-box boundary form with unconstrained endpoint coefficients. The Green
operator uses free-space kernels integrated over the finite source box.
Choose a box where the sought wavefunctions decay at the boundary. The
discretizations can produce different differential and integral residuals.
Legendre grids retain their Green and local potential operations. Kinetic
energy and `eigensolve` require Lobatto axes.

## Iteration and diagnostics

Every sweep uses an old orthonormal block, updates the states sequentially
with shared scratch, and orthonormalizes the entire candidate block twice
before accepting it. The small projected Hamiltonian yields ordered Ritz
values at every sweep. `rotation=:final` rotates the spatial states only at
termination. `:each_iteration` and `:periodic` also rotate during the
solve, using `rotation_interval` for the latter.

`update=:residual` applies the negative-energy free-space resolvent to
the differential block residual and subtracts the damped correction.
`update=:direct` uses the nonkinetic operator and includes the compensating
energy term in the unnormalized integral update. A `HamiltonOperator`
provides its decomposition. For a general custom Hamiltonian, explicitly
supply `potential` and its matching `kinetic` if needed. The fixed shift
in hartree is independent of the physical energy zero. A positive starting
Ritz value is valid. `shift_strategy=:adaptive` uses the lowest eligible
Ritz energy as a common shift. `:orbital` uses separate energies on
canonical sweeps and the common shift on other sweeps. Values above
`-shift_floor` fall back to the configured negative shift.

Set `energy_tol`, `subspace_tol` or `residual_tol` to `nothing` to disable
that check. All enabled checks must pass. With all three disabled, an
initial block with all-negative Ritz energies satisfies the stopping rules
at sweep zero. Energy change is the largest
change among sorted Ritz energies. Subspace change is the sine of the
largest principal angle between successive blocks. The matrix Frobenius
norm of the overlap defect measures orthogonality. The primary residual is
the block norm of the differential residual in hartree for residual updates
and the dimensionless unnormalized integral residual for direct updates.
The differential residual relative scale is the larger of 1 hartree and the
largest absolute Ritz energy. Per-state final residuals use the corresponding
canonical values and scales. The solver reports both residuals at termination
when the decomposition is available. Use `integral_cadence` for intermediate
secondary integral checks. The Helmholtz counts include diagnostic
applications and any trial update computed before the stopping decision. `verbosity=0` is silent, 1 prints a summary, and
2 prints the full recorded iteration metrics. `io` selects the stream.

This CPU solver supports real and complex Float32 and Float64 blocks. Small
eigendecompositions and convergence decisions are outside the operation-level
automatic differentiation interface. See the [fixed-grid measurements and
memory estimates](../reports/milestone2-results.md) for observed convergence and accuracy.
