# Changing numerical and storage types

Load the modern Galerkin submodules to choose numerical precision and
storage independently.

```@example precision
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful

grid = ElementGridSymmetricBox(Float32, 5u"Å"; nelements=2, npoints=5)
state = QuantumState(grid, (x,y,z) -> exp(-(x*x+y*y+z*z)))
grid64 = ElementGridArray(Float64, grid)
state64 = QuantumState(grid64, state)
eltype(state), eltype(state64)
```

A precision conversion rebuilds the grid and kernel factors using the
stored geometry and quadrature policies. An existing wave function retains
the accuracy of its original coefficients after conversion. For a storage
conversion, the numerical factors are transferred directly. For example,
after loading AMDGPU, use

```julia
device_grid = ElementGridArray(grid; array_type=ROCArray)
device_state = QuantumState(device_grid, state)
host_grid = ElementGridArray(device_grid; array_type=Array)
host_state = QuantumState(host_grid, device_state)
```

The same interface accepts `CuArray` with CUDA. Use `similar(grid, T)` to
allocate an uninitialized grid-shaped array on the grid's backend. See
[GPU electronic structure](gpu-electronic-structure.md) for device setup,
memory and XC library selection. The old six-dimensional states and
`convert_array_type` examples belong to the legacy top-level API.
