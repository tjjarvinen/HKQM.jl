# Milestone 8 implementation and validation

The reviewed baseline was `01c787d` (Milestone 7). The modern API and
visualization implementation is in `8a2e797`, with regression coverage
and additional validation in `855a6a1`. Follow-up fixes cover explicit
grid binding on restart (`244b738`), indexing (`d78e6a9`), unit conversion
(`2c64e72`) and the shared modern grid accessor (`870ca01`). See the [API migration
guide](milestone8-api.md) for executable examples and changed defaults.

## Scientific behavior

Modern Lobatto calculations default to exact Galerkin mass. Use
`mass_matrix=:lumped` to reproduce runs that relied on the former diagonal
default. Tests exercise both metrics. In-place Green application now
performs projection, and separate load routines expose the unprojected
Galerkin load. The quadrature and tail formulas, positive kernel
normalization, HF product conventions, magnetic sign, and SCF iteration
methods were retained. The `particle_in_box` seed uses each axis's lower
bound as its origin, including for off-origin boxes.

The methodological change relative to the legacy path is the modern
three-axis tensor product of global nodal coefficients. Lobatto neighbors
share their trace coefficient. The Gaussian factors assemble a weak load,
and the active separable mass inverse produces the coefficient vector.
Exact local multiplication similarly forms a Gauss–Legendre weak load
before projection, which changes how sequential multiplication composes.
The legacy six-index tensor layout and its plotting helpers remain available
for existing legacy code. Fixed-grid evidence for the modern numerical
methods is in the reports for [kernel and Gaussian accuracy](milestone1-results.md),
[Lobatto kinetic energy](milestone2-results.md), [restricted HF](milestone3-results.md),
[DFT](milestone5-results.md) and [magnetic response](milestone7-results.md).

For CPU Float32 and ComplexF32 coefficient inner products, the accumulator
uses Float64 and ComplexF64 respectively, and the result is rounded to the
coefficient type. In a 128³ synthetic CPU check with one unit term and
2,097,151 terms of `Float32(1e-5)`, the Float64 reference was
21.971509470215096, the earlier FP32 BLAS dot gave 21.976814, and the new
reduction gave the correctly rounded Float32 value 21.97151. This check
exercises accumulation independently of grid construction. The device
reduction and precision of resident coefficients are unchanged.

## CPU validation

The `01c787d` baseline passed 1,192 default CPU assertions. The migrated
default CPU suite passed 1,343 assertions in 39 test sets on Julia 1.13.6,
with Libxc.jl 0.3.27 and KernelAbstractions 0.9.48. This includes 148
focused Milestone 8 assertions. A separate check passed four unit-conversion
assertions for dimensionless field functions.

```sh
julia --project test/runtests.jl
julia --project -e 'include("test/test-milestone8.jl")'
```

## Device validation

The RX 6800 XT (`gfx1030`) runs on Julia 1.11.9, AMDGPU 2.13.1 and
KernelAbstractions 0.10.9 passed 335 assertions in each of native HIP and
explicitly staged mode. The runs used the Milestone 6–8 device suites,
disabled scalar indexing and selected Libxc 7.2.2 host and HIP builds. It covered Float32/64 and complex
coefficients, both mass choices, device and host transfers, Green and
potential actions, fixed-state forward derivatives, Schrödinger, RHF,
hybrid DFT and magnetic response. Unsupported third-order native XC
derivatives were diagnosed. Standard DFT identifiers on a device accepted
the configured native library and raised an error when that library was
omitted.

The installed AMDGPU release hit the known generated-function
`KernelState` load-order error on unpatched Julia 1.12.7 and 1.13.6
environments, before reaching the HKQM GPU assertions. Both native and staged runs also passed
335 assertions each on Julia 1.12.7 using the temporary AMDGPU load-order
workaround documented in Milestone 6. That workaround was applied only to
a copy of AMDGPU in the test environment. NVIDIA hardware
was unavailable. These are small-grid parity tests. Full large-grid SCF
and operating-system and driver coverage remain unverified.

The device runs included `test-milestone6-gpu.jl`, `test-milestone7-gpu.jl`
and `test-milestone8-gpu.jl` in the same process, with `--amdgpu` and with
`--amdgpu --staged-xc` in separate runs. See the [GPU guide](../manual/gpu-electronic-structure.md)
for the optional package and Libxc library setup.

## Visualization and export

On Julia 1.13.6, the final CairoMakie smoke suite passed 20 assertions.
The preceding GLMakie and WGLMakie smoke runs passed 18 assertions each. CairoMakie saved a current plot and an isosurface
render. GLMakie saved a figure and opened it on the local X display.
WGLMakie exported a standalone HTML scene. No interactive browser session
was used. The Documenter build generated the manual in a local directory.

The 65³ manufactured grid was exported with compressed and uncompressed
binary data. The independent Python decoder and VTK 9.7.3 agreed on all
coordinates, shapes, scalar values, real and imaginary arrays, and xyz
current components. The analytic circulation and the companion TOML scales
were checked. VTK's Slice, Glyph and Stream Tracer filters produced output
for both files. The ParaView desktop GUI was unavailable.

```sh
julia --project development/examples/visualization-smoke.jl /tmp/hkqm-demo.vtr
python3 development/examples/validate-current-vtr.py --vtk /tmp/hkqm-demo.vtr
julia --project=/tmp/hkqm-plot test/test-milestone8-makie.jl
julia --project=/tmp/hkqm-plot test/test-milestone8-makie.jl --glmakie
julia --project=/tmp/hkqm-plot test/test-milestone8-makie.jl --wglmakie
```

## Remaining scope

Explicit CPU-resident Green-only offloading is deferred. Resident CPU and
device paths and explicit coefficient transfers remain available. Arbitrary
integration planes, a modern toroidal–poloidal decomposition, and quantitative
Gaussian-ring/benzene studies remain future work. The 65³ visual fixture is
manufactured data and the ring example is a configurable model. Neither
establishes a physical production result or a recommended basis resolution.

The six-center driver was exercised with two elements per axis and three
local nodes (5³ unique nodes). It completed and reported an unbound
candidate, so the driver skipped response and export for that run.
