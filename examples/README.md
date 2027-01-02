# HKQM examples

Install HKQM and the shared units packages in your Julia project directory.

```julia
using Pkg
Pkg.add(url="https://github.com/tjjarvinen/HKQM.jl.git")
Pkg.add(["Unitful", "UnitfulAtomic"])
```

Download a script and run it with `julia --project=. script-name.jl` from
that project directory. Install any additional packages with `Pkg.add` in
the same environment.

| Script | Additional packages | Output and resources |
| --- | --- | --- |
| [poisson-helmholtz.jl](poisson-helmholtz.jl) | None | Gaussian reference errors for both kernels. Small CPU run. |
| [electronic-structure.jl](electronic-structure.jl) | AtomsBase | H₂ RHF and B3LYP energies, residuals and electron number. Small CPU run. |
| [magnetic-ring.jl](magnetic-ring.jl) | CairoMakie for the optional plot | Six-well B3LYP current response and signed flux. Allow several minutes and roughly 1.5 GiB process memory. |
| [gpu-electronic-structure.jl](gpu-electronic-structure.jl) | AtomsBase and one of AMDGPU, CUDA or oneAPI | H₂ B3LYP energy and residual. Select the backend block for your GPU. XC is staged through CPU Libxc. |

The GPU example uses Float64. The commented Intel option requires
a device with double-precision support.

See the [published manual](https://tjjarvinen.github.io/HKQM.jl/dev/) for
the interfaces and numerical settings. Historical drivers and measurements
are indexed in [development records](../development/).
