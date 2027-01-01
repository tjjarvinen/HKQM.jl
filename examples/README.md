# HKQM examples

From the package root, run `julia --project -e 'using Pkg; Pkg.instantiate()'`
before running the examples.

The Julia files are arranged as notebook-style lessons. `# %% [markdown]`
marks the explanation for the next code cell, and `# %%` marks executable
Julia. Read or evaluate the cells in order. From a Julia REPL, include the
file to load its functions, then call the example with the settings you
want to explore. For example, these cells compare polynomial degrees at a
fixed box size. The script commands below run the full lessons with their
default settings.

```julia
include("examples/poisson-helmholtz.jl")
coarse = gaussian_kernels()
refined = gaussian_kernels(; npoints=9)
```

| Command | Output and scale |
| --- | --- |
| `julia --project examples/poisson-helmholtz.jl` | Gaussian Coulomb and screened errors on 25³ nodes. Increase `nelements` or `npoints` in `gaussian_kernels` for a refinement check. |
| `julia --project examples/electronic-structure.jl` | Restricted HF and B3LYP for regularized H₂, with orbital energies, residuals and integrated electron density. Increase `npoints` or revise the element boundaries to refine the model calculation. |
| `julia --project examples/magnetic-ring.jl --smoke` | 15³ grid and five B3LYP SCF sweeps as a setup check. |
| `julia --project --threads=8 examples/magnetic-ring.jl --plan` | Grid construction and storage estimates for the 129³ exact-mass target. |
| `julia --project --threads=8 examples/magnetic-ring.jl --vtk --components` | Six-electron B3LYP response, signed flux, moment, continuity and component checks. Add `--rhf` to run the HF comparison. |

The Gaussian and molecular examples are small CPU runs. Magnetic response
includes many additional SCF-like sweeps on complex differentiated
coefficients. See the [ring tutorial](../docs/src/magnetic-ring.md)
and [measured cases](../development/reports/milestone9-results.md).
Use `HKQM_RING_ELEMENTS`, `HKQM_RING_POINTS`, `HKQM_RING_BOX` and
`HKQM_RING_ITERATIONS` to set resolution, the full side length in bohr
and the response sweep count. `HKQM_RING_OUTPUT` controls the export
directory. Importing the scripts defines the example functions without
running them.

For a headless ring plot, add CairoMakie to a separate environment with
the checkout as a developed dependency, then run with `--plot`.

```sh
julia --project=/tmp/hkqm-plot -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.add("CairoMakie")'
julia --project=/tmp/hkqm-plot examples/magnetic-ring.jl --plot --vtk
```

For the optional GPU workflow, install a vendor package in a separate
environment. The staged option keeps orbitals and operator actions on
the selected device and evaluates XC batches on the CPU.

```sh
julia --project=/tmp/hkqm-gpu -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.add(["AMDGPU","AtomsBase","Unitful","UnitfulAtomic"])'
julia --project=/tmp/hkqm-gpu examples/gpu-electronic-structure.jl --amdgpu --staged-xc
```

For NVIDIA install CUDA and select `--cuda`. For native XC include the
GPU example and call `gpu_hydrogen` with a compatible
`xc_library=LibxcLibrary(path; prototype, interop)`.
The interop callback must synchronize the matching runtime and context.
See [Numerical settings](../docs/src/numerical-settings.md).

For example, with AMDGPU loaded and a HIP-enabled Libxc shared library,
use the same device for the prototype, grid and all native calls.

```julia
include("examples/gpu-electronic-structure.jl")
using AMDGPU
AMDGPU.allowscalar(false)

function hip_interop(f, array)
    AMDGPU.device(array) == AMDGPU.device() || error("Libxc HIP device mismatch")
    AMDGPU.HIP.device_synchronize()
    try
        return f()
    finally
        AMDGPU.HIP.device_synchronize()
    end
end

prototype = ROCArray(Float64[0])
library = LibxcLibrary(ENV["HKQM_LIBXC_DEVICE"]; prototype, interop=hip_interop)
gpu_hydrogen(ROCArray; xc_library=library)
```
