# Numerical settings

## Choose a starting grid

For a molecule, `generate_grid` pads the geometry's bounding box and
divides each axis into equal elements within the target maximum width.
The `:low`, `:medium` and `:high` resolution presets target widths of
4, 3 and 2 bohr. Padding presets add 4, 6 and 8 bohr on each side.
Both default to `:medium` and the local node count defaults to nine.
Override widths or padding with one length or a three-axis tuple.

For the `molecule` from [Electronic structure](@ref), an automatic
starting grid can be constructed separately. The molecular solvers also
take these settings in `grid_options` when `grid` is omitted.

```julia
auto_grid = generate_grid(molecule; target_width=2u"bohr", padding=:medium, npoints=5)
size(auto_grid)
```

## Test one source of error at a time

| Error source | What to vary or inspect |
| --- | --- |
| Finite box | Increase padding at a similar element width. Compare orbital amplitudes near the outer faces, energies and the property of interest on the same physical region. |
| Spatial resolution | Reduce element widths or raise the element degree on a fixed box and with a fixed nuclear model. |
| Nuclear regularization | Reduce smoothing only after the fixed-model calculation is resolved. Repeat spatial checks at the new scale. |
| Local, product and XC quadrature | On the same grid, vary the quadrature for local potential, orbital products or XC. For instance, change `local_options=(; quadrature=8)` or `xc_quadrature=8` separately. The lumped metric uses nodal quadrature where collocation applies. |
| Green operator | Improve the auxiliary rule at fixed cutoff first. Then change cutoff and compare the effect of the [leading tail correction](@ref gaussian-tail). |
| Iterations | Tighten the orbital residual tolerance or increase response sweep count and compare the actual observable. |

`poisson_accuracy(grid)` and `helmholtz_accuracy(grid; k=1.2u"bohr^-1")`
compare the actual grid and kernels with Gaussian references. They test
Green operations on those sources. Molecular accuracy also depends on the
chosen Hamiltonian, basis and solver.

If a candidate is unbound, inspect its energy relative to the exterior
potential and verify the trial space and box. Large residuals can indicate
a poor initial symmetry block or an unstable step. Try smaller damping
or a more negative shift, then check the history before increasing
`maxiter`. Setting `verbosity=1` exposes progress. `residual_tol` tests
the orbital equations for the residual update, while `energy_tol` and
`subspace_tol` test changes between sweeps. Setting either of the latter
to `nothing` disables that criterion. A large response tangent residual
calls for checking the reference and the response step, and then testing
more sweeps. Poor continuity can persist after residual convergence.
Check the spatial grid and gauge separately.

## Select precision and estimate memory

The grid number type controls coordinate precision and the default
coefficient and kernel types. `kernel_type` changes the stored Gaussian
factors. `precision` sets the baseline BigFloat construction precision in
bits, before guard precision and storage rounding. Green operations can
use more general floating types, including BigFloat on the CPU. Complete
eigensolve and restricted SCF require Float32 or Float64 real components,
with the corresponding complex types for complex states. First-order
response adds one tangent per real component. Libxc evaluates in Float64.
DFT requires XC energies and first derivatives, and differentiated XC
action requires second derivatives. Inspect availability with `xc_metadata`.

```julia
using HKQM: MiB, GiB

estimate = estimate_memory(auto_grid; method=:dft, electron_count=2, budget=2GiB)
host_GiB = estimate.bytes.host / GiB
bounded_potential = LocalPotential(well; max_workspace_bytes=16MiB)
```

A MiB is 2²⁰ bytes and a GiB is 2³⁰ bytes. The estimator budget checks a
logical allocation estimate with headroom. It does not impose a process
memory limit. Actual memory includes allocator pools, retained results
and vendor workspace. Complex response adds tangent fields and scratch
beyond a complex SCF estimate. The local workspace limit covers local
interpolation rules, cached samples and lane buffers. Projection and
Green scratch are separate. Use `xc_batch_size` to tune XC batch storage.
A grid that fits in memory can still be too large for full SCF or response.

## [CPU and device execution](@id device-execution)

CPU arrays are the default. Use Julia's `--threads` and control BLAS
threads separately when benchmarking to avoid oversubscribing the CPU.
For a supported device, install its array package, such as
`Pkg.add("AMDGPU")`. Set `array_type=ROCArray` when constructing the grid,
or transfer the factors and state block used above.

```julia
using AMDGPU
AMDGPU.functional() && !isempty(AMDGPU.devices()) || error("A functional AMDGPU device is required")
AMDGPU.allowscalar(false)

host_grid = get_elementgrid(bound_state)
device_grid = ElementGridArray(host_grid; array_type=ROCArray)
device_states = get_states(bound_state, device_grid)
```

This changes storage while preserving the representation. To rebuild
factors at another number type, use `ElementGridArray(Float32, host_grid)`,
for example. Segmented auxiliary quadrature is rebuilt at the new
precision. An explicit rule retains the input accuracy.

For DFT on device arrays, explicitly choose `XCFunctional(:b3lyp;
mode=:staged)` to transfer XC batches to CPU Libxc and return derivatives
to the device. Close the functional after use. SCF operators and orbital
arrays stay on the device. The native policy requires a compatible device
Libxc library and synchronized interop callback, supplied through
`LibxcLibrary(path; prototype, interop)` and `xc_library`, or through a
configured native functional. Missing native configuration raises an error.
See [Examples](@ref) for a staged GPU script with AMDGPU, CUDA and
oneAPI backend choices.
