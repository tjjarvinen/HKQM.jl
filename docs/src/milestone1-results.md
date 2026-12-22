# Milestone 1 accuracy and performance

The study uses full-space Gaussian references through
`poisson_accuracy` and `helmholtz_accuracy`. The reference grid uses four
width-3 elements per axis on a cube from −6 to 6 bohr, 16 Lobatto nodes
per element, Float64 coordinates and storage, and 256-bit construction.
Unless shown otherwise, the Gaussian is centered at the origin and its
density or solution exponent is 1 in inverse bohr squared. The Helmholtz
comparison uses k = 1 in inverse bohr. Max errors use inverse bohr for
Poisson and a dimensionless scale for the manufactured Helmholtz solution.
Integrated errors are errors in the full continuous source–solution
overlap, evaluated numerically with the grid quadrature. Their units are
inverse bohr for Poisson and bohr for the manufactured Helmholtz test.

The reference auxiliary rule uses bounds
`(0, 0.125, 0.5, 2, 8, 32, 128, 512, 2048, 8192)` in inverse bohr and
counts `(20, 18, 18, 16, 12, 10, 10, 10, 10)`, for 124 points. The
first few intervals resolve the broad spatial contributions and the
small-t turnover in the Yukawa weight. Cutoff sweeps append intervals
without changing the common quadrature points.

## Reproduction

From the repository root, instantiate the package and run the studies.
The analysis scripts write small CSV files with all case settings.

```sh
julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia --project -t4 benchmark/milestone1.jl /tmp/milestone1
julia --project -t4 benchmark/milestone1-blocks.jl /tmp/milestone1
julia --project -t4 benchmark/milestone1-legacy.jl /tmp/milestone1
```

Append case labels after the output directory to rerun selected cases.
The checked measurements are in `benchmark/milestone1-results/`.
They were taken on x86-64 Linux, AMD Ryzen 9 9950X, Julia 1.12.7,
OpenBLAS with one BLAS thread, and four Julia threads except where indicated.
The resolved environment included PolynomialBases 0.4.28, FastGaussQuadrature
1.3.0, QuadGK 2.11.3, ForwardDiff 0.10.39, Unitful 1.29.0,
SpecialFunctions 2.9.2 and TensorOperations 5.8.5.

Each setup time is the median of two builds after one first build, which
includes compilation the first time a method is exercised. Each cached
application and projection is the median of three calls after a warm-up.
The projection stopwatch excludes copying the input load into its
mutable destination. Both Lobatto modes use the same kernels for the
comparison. The shared setup in those rows includes exact mass assembly and
factorization. Kernel bytes count shared axes once and include auxiliary
vectors. Workspace payload estimates count the two contraction arrays and,
for exact Lobatto projection, one temporary permutation. Cached allocation
bytes also include the output, projection permutations and runtime overhead.
These timings are local wall-clock measurements and can vary with CPU load.

## Spatial convergence and projection

| Grid | P max | P rel. L2 | P overlap | H max | H rel. L2 | H overlap | Setup s | H projection ms | H cached ms | Kernels MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 Lobatto exact | 4.50e-04 | 3.06e-05 | 3.53e-05 | 1.13e-03 | 9.81e-04 | 6.41e-04 | 1.67 | 0.86 | 7.9 | 0.80 |
| 12 Lobatto exact | 1.04e-05 | 3.95e-07 | 5.44e-09 | 1.03e-04 | 2.15e-05 | 1.70e-07 | 2.58 | 1.86 | 32.1 | 1.92 |
| 12 Lobatto lumped | 1.62e-05 | 6.17e-07 | 5.42e-09 | 5.87e-05 | 2.52e-05 | 1.75e-07 | 2.58 | 0.07 | 30.1 | 1.92 |
| 16 Lobatto exact | 3.72e-08 | 1.55e-09 | 2.99e-09 | 1.49e-07 | 3.57e-08 | 1.29e-08 | 4.13 | 4.99 | 98.1 | 3.52 |
| 16 Lobatto lumped | 5.46e-08 | 4.95e-09 | 2.99e-09 | 1.20e-06 | 4.34e-07 | 1.29e-08 | 4.13 | 0.18 | 100.8 | 3.52 |
| 16 Legendre | 9.68e-09 | 1.37e-09 | 2.99e-09 | 4.23e-08 | 3.74e-08 | 1.29e-08 | 5.51 | 0.21 | 105.5 | 3.88 |
| 24 Lobatto exact | 8.45e-09 | 1.31e-09 | 2.99e-09 | 2.62e-08 | 1.76e-08 | 1.29e-08 | 12.10 | 22.41 | 538.1 | 8.18 |
| 24 Lobatto lumped | 8.45e-09 | 1.31e-09 | 2.99e-09 | 2.62e-08 | 1.76e-08 | 1.29e-08 | 12.10 | 0.63 | 514.5 | 8.18 |
| 32 Lobatto exact | 8.45e-09 | 1.31e-09 | 2.99e-09 | 2.62e-08 | 1.76e-08 | 1.29e-08 | 25.87 | 66.00 | 1941.0 | 14.78 |

With 16 nodes, exact Lobatto projection brings the k = 1 maximum error
below 10⁻⁶ at a small cost relative to the full operator. At 12 nodes the
lumped projection gives a smaller Helmholtz maximum error, while exact gives
smaller relative L2 error. At 24 nodes the two projections agree to the
scale of the remaining auxiliary error. Keep `:lumped` as the compatibility
default and select `:exact` for smooth Lobatto grids at borderline
resolution, especially if nodal Helmholtz errors matter. Legendre uses the
same projection for either setting.

Keeping the two central width-3 elements fixed and increasing the box gave the following errors. The half-width-3 box truncates enough source to dominate both equations.

| Half-width (bohr) | P max | H max | P overlap | H overlap |
| --- | --- | --- | --- | --- |
| 3 | 2.87e-05 | 1.43e-04 | 4.03e-05 | 1.46e-07 |
| 4.5 | 3.72e-08 | 1.51e-07 | 3.24e-09 | 1.29e-08 |
| 6 | 3.72e-08 | 1.49e-07 | 2.99e-09 | 1.29e-08 |

At the reference resolution, moving the Poisson center to (0.08, −0.6, 0.2) with alpha = 1.4 gave a maximum error of 9.77e−8. For the centered Gaussian, the Helmholtz maximum errors at k = 0, 0.15 and 4 were 1.45e−7, 1.46e−7 and 2.02e−7. The anisotropic case used alpha = 0.8, center (0.05, 0.18, −0.04), and independent axis bounds recorded in the CSV. Its maximum errors were 1.15e−8 for Poisson and 8.62e−8 for Helmholtz at k = 0.6.

At 32 nodes per element, the stored kernels occupied 14.8 MiB with shared axes. Full setup and application were substantially more expensive than at 24 nodes, with similar errors at the same auxiliary cutoff.

## Auxiliary resolution and numerical types

| Auxiliary case | Points | P max | H max | H rel. L2 | H cached ms |
| --- | --- | --- | --- | --- | --- |
| Cutoff 32 | 84 | 5.51e-04 | 1.71e-03 | 1.14e-03 | 67.4 |
| Cutoff 128 | 94 | 3.45e-05 | 1.07e-04 | 7.16e-05 | 75.0 |
| Cutoff 512 | 104 | 2.18e-06 | 6.80e-06 | 4.47e-06 | 82.5 |
| Cutoff 2048 | 114 | 1.63e-07 | 5.40e-07 | 2.81e-07 | 87.9 |
| Reference | 124 | 3.72e-08 | 1.49e-07 | 3.57e-08 | 98.1 |
| Half the counts | 62 | 2.02e-06 | 5.74e-06 | 3.91e-06 | 50.1 |
| Redistributed intervals | 124 | 3.71e-08 | 9.30e-08 | 8.19e-07 | 97.3 |
| Historical default | 96 | 3.34e-03 | 5.80e-04 | 6.83e-03 | 75.7 |
| 24 spatial nodes | 124 | 8.45e-09 | 2.62e-08 | 1.76e-08 | 538.1 |
| 24 spatial nodes, cutoff 32768 | 134 | 5.72e-10 | 1.76e-09 | 1.19e-09 | 544.4 |

For smooth sources on the tested bohr scale, start with the segmented rule
above for sub-microhartree Coulomb overlaps or 10⁻⁶ manufactured-solution
errors. Use the public diagnostic with the intended width, displacement and
k to confirm the setting. The historical default of three wide intervals
remains available as the constructor default. It can miss relevant small-t
structure and its cutoff of 800 is too short for some 10⁻⁶ targets.

The leading large-t nodal contribution for a smooth interior source is
approximately π times the local source divided by the cutoff squared. In
Galerkin form this becomes a mass-weighted contribution to the load. The
legacy correction acts on nodal values directly. The implemented operator
uses resolved cutoff extension to reach the Gaussian targets.

| Configuration | P max | H max | Setup s | H cached ms | Kernels MiB | H allocated MiB |
| --- | --- | --- | --- | --- | --- | --- |
| Float64 | 3.72e-08 | 1.49e-07 | 4.13 | 98.1 | 3.52 | 8.77 |
| Float32 throughout | 2.28e-05 | 1.93e-05 | 4.45 | 50.9 | 1.76 | 4.40 |
| Float32 storage, Float64 application | 4.40e-08 | 1.52e-07 | 4.93 | 630.6 | 1.76 | 8.77 |
| 128-bit baseline with guards | 3.72e-08 | 1.49e-07 | 3.67 | 103.8 | 3.52 | 8.77 |
| 512-bit baseline | 3.72e-08 | 1.49e-07 | 7.11 | 97.1 | 3.52 | 8.77 |
| 256-bit baseline, one task | 3.72e-08 | 1.49e-07 | 12.30 | 97.8 | 3.52 | 8.77 |

Construction and application use separate precision choices. The reference Float32 run reduced stored kernel bytes and warmed application time by about half, with maximum errors near 2e−5 on this grid. Float32 storage with a Float64 application preserved the measured accuracy much more closely, at a higher mixed-type contraction cost. Use Float64 arithmetic when the target is 10⁻⁶ on this grid. Requesting 512 bits gave no visible advantage for these Float64 storage cases. The constructor uses a degree-dependent precision floor and extra guard bits for small t and unequal element scales. Prefer the 256-bit default for high-degree or narrow elements, and confirm unusual grids using the diagnostic.

With the historical 96-node auxiliary rule, a single Julia thread and the same two-element 12-node Lobatto axis in all dimensions, the baseline warmed median setup was 23.15 s and the new median was 0.960 s (three samples). The first measured builds took 29.97 s and 6.16 s. Reused basis coefficients, symmetric element-pair assembly and shared axes all contribute to this result. The four-task reference setup took 4.13 s compared with 12.30 s using one task, with identical diagnostic errors.

To reproduce the baseline/current setup comparison, run the snippet in
each checkout with `julia --project --threads=1` and one BLAS thread.

```julia
using HKQM.HelmholtzKernel, Statistics
axis = ElementGridVectorLobatto(ElementVector(-3., 0., 3.), 12)
build() = ElementGridArray(axis, axis, axis)
@show @elapsed build()
@show median([@elapsed build() for _ in 1:3])
```


## Independent one-dimensional reference

The reference samples the Lagrange cardinal products by their defining
polynomials in local coordinates and integrates the original Gaussian with
nested QuadGK in 192-bit arithmetic. Large-t cases transform the inner
integration to z = t(y − x), split it around the ridge at zero, and supply
the outer knots where the inner interval changes. Gaussian tails beyond
|z| = 12 have negligible absolute contribution at the reported scales.
The tighter calculation uses relative tolerance 10⁻¹⁹ and a small absolute
tolerance for entries near zero. The measured change between the two
reference integrations appears in `blocks.csv`.

| Case | t | Requested bits | Entries | Max absolute | Norm relative | Reference change |
| --- | --- | --- | --- | --- | --- | --- |
| small_t | 1.0e-6 | 256 | 12 | 1.17e-17 | 4.12e-17 | 0.00e+00 |
| overlap | 1.7 | 256 | 12 | 7.84e-18 | 4.05e-17 | 6.02e-40 |
| touch | 18.0 | 256 | 9 | 3.10e-20 | 2.32e-17 | 4.04e-36 |
| separated | 1.2 | 256 | 6 | 2.78e-18 | 6.51e-17 | 0.00e+00 |
| order32 | 90.0 | 128 | 4 | 1.22e-20 | 2.95e-17 | 6.73e-34 |
| order32 | 90.0 | 256 | 4 | 1.22e-20 | 2.95e-17 | 6.73e-34 |
| order32 | 90.0 | 512 | 4 | 1.22e-20 | 2.95e-17 | 6.73e-34 |

For the translated 32-node block the table norms are over four representative entries, including an endpoint and an interior diagonal. The full block was checked for finite entries and precision agreement in CI. Before adding the degree floor, the 128-bit case had a maximum absolute error of about 104 on those entries. The guarded construction raises that case to at least 256 working bits, while retaining direct conversion from BigFloat to the requested storage type.

## Legacy comparison

| Cutoff | Equation | Legacy max | Galerkin max | Galerkin rel. L2 | Legacy cached ms | Galerkin cached ms |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | Poisson | 8.71e-03 | 8.71e-03 | 1.36e-03 | 119.7 | 61.1 |
| 8 | Helmholtz | 2.68e-02 | 2.68e-02 | 1.81e-02 | 119.0 | 57.7 |
| 8192 | Poisson | 7.23e+00 | 9.68e-09 | 1.37e-09 | 210.3 | 103.0 |
| 8192 | Helmholtz | 1.73e+01 | 4.23e-08 | 3.74e-08 | 205.9 | 101.0 |

The comparison uses identical uniform Legendre spatial nodes with 16 points
per element, the same source samples and auxiliary nodes and weights, and
transposes the legacy six-dimensional ordering into the new Cartesian
ordering. The legacy output is already nodal. The new operator projects the
Galerkin load once. Both paths use the positive kernel and omit a tail
correction. The cached legacy rows use the original 5D tensor and contraction
with an independent accumulator. The stock reducer can reuse mutable results
between auxiliary terms. The difference is recorded separately in
`legacy.csv`. The legacy source-quadrature collocation also retains a
finite diagonal source weight as t grows, which explains the large error at
the extended cutoff. At cutoff 8 both paths were dominated by truncation.

The exploratory 8 Å box with six 16-node Lobatto elements is also included. Using the workspace script’s wavefunction exponent 0.5 Å⁻² (density exponent 1 Å⁻²), the signed overlap was -0.422222336 hartree against -0.422222327 hartree. With density exponent 4 Å⁻², corresponding to the scale of the May 2026 reference, the overlap was -0.844443334 hartree against -0.844444653 hartree. Both use the historical auxiliary intervals in native inverse ångström. The historical reported numerical overlap was −0.84443527 hartree. Its full original parameters beyond the recorded comparison are unavailable.

## Verification and scope

The unchanged planning checkout at `1394c91` passed 99 assertions with
`Pkg.test()` on Julia 1.12.7. The milestone checkout passed 261 assertions
with that command on Julia 1.12.7 (four Julia threads) and 1.10.14 (two
threads). The 1.10 run used a separate resolved manifest. The test target
already depended on the package, and now lists QuadGK directly for
the independent references. No dependency compatibility bounds changed.
The full documentation build rendered with warnings from existing
`guide.md` examples involving legacy bindings and dependencies.
The new documentation pages and their Julia examples were checked locally.

The implementation changes are concentrated in
`HelmholtzKernel/{elements,newkernels,geensfunctions-new}.jl` and the
module exports. `QuantumSystem/{utils,electronic_structure,test-accuracy}.jl`
contains the Unitful adapters and public diagnostics. The regression runner
includes `test/test-milestone1.jl`, with numerical reference integrands
in `test/kernel-reference.jl`. The user guide and this report are included
in the Documenter navigation.

The package tests cover endpoint assembly, exact and lumped projection,
spatial grids that differ across axes, repeatable threaded setup, the
k = 0 limit, Float64, Float32, mixed precision, ComplexF64, ComplexF32,
a BigFloat smoke case, and Unitful bohr–ångström equivalence. ForwardDiff
is checked through the source and a nonlinear real objective on complex
data. The k derivative is compared with an independently assembled
Kronecker contraction using differentiated auxiliary weights, and with a
centered finite difference. The high-level state wrapper is differentiated
through its inverse-length conversion. Source differentiation and k
differentiation run with each mass option. The comparisons use relative
tolerances of 8 × 10⁻¹³ for Float64 and 3 × 10⁻⁶ for Float32.
CI additionally checks maximum, weighted relative L2 and integrated errors
below 10⁻⁶ for the fixed 16-node exact-Lobatto reference cases.

The milestone validates CPU Green's function integration and projection.
Integration and bracket operators continue to use grid quadrature. Bound-state solver validation and electronic-structure
validation remain separate milestones.
