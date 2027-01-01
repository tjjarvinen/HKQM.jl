# GPU electronic structure

The numerical framework selects storage with the existing `array_type` keyword
on `ElementGridArray` and `ElementGridSymmetricBox`. Load the vendor array
package in the calling application. For example, with AMDGPU loaded:

```julia
using AMDGPU
using HKQM: UnitfulAtomic, @u_str, ustrip
using HKQM.HelmholtzKernel, HKQM.QuantumSystem

AMDGPU.allowscalar(false)
grid = ElementGridSymmetricBox(Float32, 12f0u"bohr", 2, 6;
                               array_type=ROCArray, mass_matrix=:exact)
orbitals = gaussian_orbitals(grid, (CartesianGaussian((0., 0., 0.), 2.),))
potential = LocalPotential((x,y,z) -> -6f0*exp(-(.25f0*x*x+.7f0*y*y+.9f0*z*z)))
H = HamiltonOperator(potential)
result = rhf(H, orbitals; shift=-4, damping=.7, residual_tol=1f-4)
```

For NVIDIA, load CUDA and set `array_type=CuArray`. Coordinate vectors, grids, units and
auxiliary quadrature coefficients stay on the host. Spatial factors, fields
and orbitals use the selected numerical storage. For an explicitly supplied
initial state, move the coefficient array to that storage before constructing
`QuantumState`. To reuse CPU factors, upload an existing host grid with
`ElementGridArray(host_grid; array_type=ROCArray)`. For repeated Green
applications, allocate a `GreenWorkspace(grid, source)` and pass it with
`workspace`. Use `QuantumState(device_grid, state)` or the corresponding
field constructor for explicit transfers. `get_states(result, target_grid)`
copies the coefficients without transferring a Hamiltonian or Libxc handle. Each concurrent application needs independent scratch. The bound-state solver computes its projected Ritz problem on
the host and applies the rotation to the resident block.

## XC selection

The CPU default uses the Libxc.jl CPU library. To run with device-resident
orbitals and CPU evaluation of density/sigma batches, select
`XCFunctional(:pbe0; mode=:staged)` and pass that object to `dft`. Options
`xc_batch_size` on `dft` and `batch_size` on `xc_energy` or `xc_operator`
control the number of cells packed per Libxc evaluation. Staging transfers
primal FP64 density and sigma to the host and transfers the requested
derivative fields back. The weak projection stays on device.

Native mode uses a compatible Libxc 7.2.2 device build and explicit runtime
interop. The same binary supplies metadata, thresholds, handle initialization
and evaluation. Use `LibxcLibrary(path; prototype, interop)` with a small
resident array and a callback `interop(f, array)`. The callback checks array,
runtime and context compatibility, establishes visibility before `f()` and
waits for Libxc device work before returning. Use
`XCFunctional(:pbe0; library, mode=:native)` and `close(functional)` when
the functional is no longer needed. Use a single device/context for the
lifetime of the handle. The optional test harness shows the caller-side AMD
and NVIDIA synchronization boundaries. [CUDA driver synchronization](https://cuda.juliagpu.org/stable/lib/cudadrv/#CUDACore.device_synchronize)

A separately built CPU Libxc 7.2.2
can also be selected with `LibxcLibrary(path)`, including for staging.

A standard functional identifier follows the main storage. On a device,
pass `xc_library=library` with that identifier or select
`XCFunctional(identifier; library, mode=:native)`. Device storage requires
a native library unless the user selects `:staged`. An error identifies the
configuration needed when a native library is missing. Requested
derivatives must be supported by all components. Ordinary SCF uses orders
zero and one. Explicit orders zero through three follow library capabilities.
First-order ForwardDiff uses one extra order to recover tangents. Complex
orbitals generate real density and sigma. The numerical operators accept
real or complex coefficients, including a single ForwardDiff layer.

## Running tests and benchmarks

In the package directory, ordinary `julia --project -e 'using Pkg; Pkg.test()'`
uses CPU tests and needs no vendor package. To run the opt-in GPU tests, use a
separate test environment and install the backend for your system:

```sh
julia --project=/tmp/hkqm-gpu -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.add("AMDGPU")'
julia --project=/tmp/hkqm-gpu test/test-milestone6-gpu.jl --amdgpu --staged-xc
```

Use `Pkg.add("CUDA")` and `--cuda` for NVIDIA. Native XC is the opt-in GPU
test default. Set `HKQM_LIBXC_DEVICE` to the HIP or CUDA Libxc shared library
and `HKQM_LIBXC_HOST` to a matching CPU build, then omit `--staged-xc`. The
two paths should be run separately. The optional isolated-helium example
uses the same configuration.

```sh
julia --project=/tmp/hkqm-gpu development/examples/gpu-isolated-dft.jl --amdgpu --staged-xc
julia --project=/tmp/hkqm-gpu benchmark/milestone6.jl --amdgpu --staged-xc
julia --project benchmark/milestone6.jl --converge
```

The benchmark accepts `--fp32`, `--lumped`, `--converge`, and the environment
variables `HKQM_M6_ORDER`, `HKQM_M6_ELEMENTS`, `HKQM_M6_REPETITIONS` and
`HKQM_M6_OUTPUT`. It records synchronized timings in TOML. The callable
`estimate_memory(grid; method=:dft, electron_count=20)` returns logical
host/device estimates for grid and kernel factors, orbitals, Green scratch,
local solver scratch, XC scratch and headroom. It excludes vendor and
allocator pools. `estimate_execution_bytes` also accepts an experimental
byte budget. Import byte counts such as `using HKQM: MB, MiB, GiB`.
`max_workspace_bytes=1.5MiB` bounds the interpolation rules, lane buffers
and cached samples of the scoped local product workspace. It accepts
positive finite byte counts, rounds fractional bytes down, and accepts
`nothing` for no cap. Projection and Green scratch, XC batches and global
process/device memory are separate. Control the one-electron potential
workspace through the `LocalPotential` constructor and XC batch capacity
through `xc_batch_size`. Hybrid CPU-resident calculations with only Green
operations offloaded remain outside this API. See the [milestone report](../reports/milestone6-results.md)
for test status and the distinction between estimated and measured memory.


For the large-grid CPU and GPU comparison, set `HKQM_M6_LINEAR_SIZE` to
`128`, `256`, or `128,256` for both in one run. Add `--large-electronic` to include fixed-state HF,
semilocal PBE0 XC and one RHF and PBE0 SCF sweep. The large-grid driver
builds the factors once on the CPU, times both backends in order and
compares their results after timing. An invocation with native XC is:

```sh
OPENBLAS_NUM_THREADS=8 HKQM_M6_LINEAR_SIZE=128,256 HKQM_M6_REPETITIONS=3 \
  HKQM_M6_OUTPUT=benchmark/milestone6-results/local-large.toml \
  julia --threads=8 --project=/tmp/hkqm-gpu benchmark/milestone6.jl \
    --amdgpu --lumped --large-electronic
```
