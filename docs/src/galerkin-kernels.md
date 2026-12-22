# Galerkin Green's functions

`HKQM.HelmholtzKernel` provides precomputed, separable finite-element
operators for isolated systems. For a source represented by nodal coefficients,
the positive Coulomb and Yukawa kernels are respectively ``1/r`` and
``\exp(-kr)/r``. In full space, the corresponding output satisfies
``-\nabla^2 P f=4\pi f`` or ``(-\nabla^2+k^2)H_k f=4\pi f``.

`apply_poisson!` and `apply_helmholtz!` write the **Galerkin load** into a
caller-provided array. The arrays have order `(x, y, z)`. The destination must
represent the promoted calculation type. Call `project_load!` once to convert
this load to nodal coefficients, or use the allocating `apply_poisson` and
`apply_helmholtz` methods to do both steps. A grid constructed with
`mass_matrix=:exact` caches the three one-dimensional mass factorizations for
Lobatto axes and also accepts `mass_matrix=:lumped` at application time.
Both projection modes use the quadrature diagonal for Legendre axes. The
default remains `:lumped`. Quantum-state brackets use the selected mass
metric and scalar field integrals use the quadrature weights.

## Grid and quadrature

Use `ElementGridVectorLegendre` or `ElementGridVectorLobatto` for each axis.
Element widths, boundaries and polynomial degree may vary, in a common length
unit and coordinate number type. The number of nodes (N) per element
represents polynomial degree (N-1). Adjacent Lobatto elements share the
boundary coefficient. The example uses unequal intervals on one axis.

```julia
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

xy = ElementGridVectorLobatto(ElementVector(-6u"bohr", -3u"bohr", 0u"bohr",
                                          3u"bohr", 6u"bohr"), 16)
z = ElementGridVectorLegendre(ElementVector(-6u"bohr", -2u"bohr", 2u"bohr",
                                           6u"bohr"), 20)
bounds = (0., 0.125, 0.5, 2., 8., 32., 128., 512., 2048., 8192.)
counts = (20, 18, 18, 16, 12, 10, 10, 10, 10)
q = AuxiliaryGrid(Float64, bounds .* u"bohr^-1", counts)
grid = ElementGridArray(xy, xy, z; tgrid=q, mass_matrix=:exact, precision=256)

f = map(r -> exp(-sum(abs2, r)), grid)
p = apply_poisson(grid, f)
h = apply_helmholtz(grid, f, 1.0u"bohr^-1")

load = similar(f)
apply_poisson!(load, f, grid.Ttensor...)
project_load!(load, grid)
```

The default uses the segmented 124-point rule shown above, with bounds in
inverse bohr for physical grids and in native inverse length for dimensionless
grids. Pass `default_auxiliary_grid(Float64; rule=:historical)` as `tgrid` to
reproduce the former 32-point rules on `[0,20]`, `[20,100]` and `[100,800]`
in native inverse length. `AuxiliaryGrid` accepts a common count, separate
counts by interval, or explicit arrays of increasing nodes and positive
weights. A one-dimensional quadrature grid with `get_weight` also works.
Unitful nodes, weights and bounds are converted to native inverse length.
Stripped values already use native inverse length. The nodal Helmholtz method
accepts a Unitful inverse length as well.

Set `tail_correction=true` on a grid or a nodal application for the leading
large-t term. The array overloads `apply_poisson!(load, f, grid)` and
`apply_helmholtz!(load, f, grid, k)` read the same setting, whereas the
overloads taking three axis tensors integrate the stored quadrature. A
corrected load adds π/T² times the **exact** mass action at cutoff T.
Project the result once. For exact mass the nodal correction is π/T² times
the source, and lumped Lobatto applies the lumped inverse to the corrected
load. Use the correction with sufficiently large T relative to k and the
source and element scales. Smooth interior sources are its intended case.
Sources near a boundary or with limited regularity can have larger
remaining errors. An explicit rule requires cutoff metadata to enable it.

Kernels are independent of ``k``. Helmholtz multiplies each auxiliary weight
by ``\exp[-k^2/(4t^2)]``. At ``k=0`` the multiplier is one. An explicit node at
``t=0`` is permitted and the Gaussian block there is an outer product of
basis integrals. A rule with a finite weight at that node has a discrete jump
in the multiplier as ``k\to0^+``. Composite Legendre rules avoid that jump.
For axes passed individually to the raw routines, the nodes and weights must
agree across all three tensors.

## Units and numerical types

The stripped nodal result has units of the source times the square of the
native coordinate unit. The raw load includes an additional native coordinate
volume. For example, a unit Gaussian number density in `bohr^-3` produces
a Coulomb potential in `bohr^-1`. The `QuantumSystem.helmholtz_equation(source,k)`
wrapper attaches the nodal units to a `QuantumState`. The separate
Hamiltonian adapter uses the source ``-mV\psi/(2\pi\hbar^2)`` when passing
the Schrödinger update to the positive Yukawa kernel.

`QuantumSystem.electric_potential` takes signed charge-density coefficients
per native coordinate volume. Their charge unit is stored on the
`ScalarOperator`. Dimensionless charge units denote elementary charges.
The returned operator expresses the potential energy of a positive elementary
test charge in hartrees. Its sign follows the input density. Use `tail_correction` for the optional leading term. The historical
`correction` keyword remains accepted for compatibility.

`precision` selects the baseline BigFloat construction precision in bits.
Local pair coordinates and guard bits control cancellation in the primitive
evaluation. Worker tasks share one scoped precision per batch, and identical
axis objects share their kernel storage. `kernel_type` sets the real storage
type independently of both construction precision and auxiliary rule type.
The application promotes the source, stored kernels, relevant auxiliary
values and ``k``. Nodal projection also includes the grid weight type.
The following example keeps the grid, quadrature, kernels and application
in Float32, and differentiates a real objective with a complex source.

```julia
using ForwardDiff

q32 = AuxiliaryGrid(Float32, (0, 1, 5, 20), 6)
g32 = ElementGridSymmetricBox(Float32, 4f0, 1, 5;
                            tgrid=q32, kernel_type=Float32, mass_matrix=:exact)
rho = map(r -> exp(-sum(abs2, r)), g32)
u32 = apply_helmholtz(g32, rho, 1f0)
d = ForwardDiff.derivative(1f0) do k
    source = complex.(rho, k .* rho)
    sum(abs2, apply_helmholtz(g32, source, k))
end
```

## User accuracy diagnostics

```julia
p = poisson_accuracy(grid; alpha=1.1u"bohr^-2",
                     center=(0.1u"bohr", 0u"bohr", -0.3u"bohr"))
h = helmholtz_accuracy(grid; alpha=0.8u"bohr^-2", k=1.2u"bohr^-1",
                       arrays=true)
p.metrics
h.metadata
h.data.reference
```

Both functions use the supplied grid, kernels and projection. You can set
`source_type` and request the sampled source, numerical result and analytic
reference with `arrays=true`. Numeric `alpha`, `center` and `k` use the
native inverse length squared, length and inverse length respectively.
The sampled source uses the requested source type. The reference is
evaluated with at least Float64 arithmetic for diagnostics on Float32 grids.

`metadata` includes the actual native auxiliary nodes and weights. For a
composite `AuxiliaryGrid`, it also includes the native interval bounds and
the number of points per interval.

`metrics.max_absolute_error` and `max_error_location` describe the maximum
nodal error and its native coordinates. The weighted RMS is
`sqrt(sum(w .* abs2.(error)) / sum(w))`. The relative L2 error is the ratio
of weighted L2 norms and returns `nothing` for a sampled reference of norm
zero. `integrated_value` uses grid quadrature for the overlap of the sampled
source with the computed potential, with complex conjugation on the source.
The Poisson overlap is the full Coulomb integral with analytic value
``\sqrt{2\alpha/\pi}``. The electrostatic self-energy would use half this
integral. The Helmholtz overlap uses the manufactured Gaussian solution
and its analytic source integral. This quadrature-weighted diagnostic also
applies with exact mass projection. `application_seconds` measures wall
time for the nodal application alone, including allocation and first-call
compilation if present.

A maximum absolute error of ``10^{-6}`` in these benchmarks means
``10^{-6}\,\mathrm{bohr}^{-1}`` for the potential of a unit Gaussian
in bohr coordinates, or ``10^{-6}`` for the dimensionless manufactured
solution. The diagnostics compare against full-space continuous solutions.
Finite box, spatial interpolation, projection, auxiliary integration and
roundoff all contribute. The [Milestone 1 study](milestone1-results.md)
reports their measured effects on smooth Gaussian exercises.

Use [the bound-state guide](bound-states.md) for the Lobatto stiffness and
Schrödinger solver. The legacy six-dimensional implementation remains available.
