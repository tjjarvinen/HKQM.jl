# Numerical settings

## Choose a grid around the geometry

For an isolated geometry, `generate_grid` uses the requested element width
and adds padding around the atoms. This example starts from the same
1.4-bohr H₂ geometry used in the [electronic structure lesson](electronic-structure.md).

```julia
using AtomsBase, HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

positions = ([0, 0, -0.7] .* u"bohr", [0, 0, 0.7] .* u"bohr")
molecule = isolated_system([Atom(:H, position) for position in positions])

molecular_grid = generate_grid(
    molecule; target_width=2u"bohr", padding=8u"bohr", npoints=9,
)
size(molecular_grid)
```

Increase the padding at comparable element width to test the boundary.
Refine the elements or raise the degree to resolve features while keeping
the physical domain fixed. Compare the quantity of interest, the solver
status, and the residuals across grids.

The exact mass metric is the default. `mass_matrix=:lumped` uses
diagonal nodal weights and changes the projected operators. Local
Gauss–Legendre quadrature controls products on exact-mass grids.
Auxiliary quadrature for the Green operator uses a separate
one-dimensional rule. Start with the segmented default and use
`poisson_accuracy` and `helmholtz_accuracy` to inspect Gaussian errors on
the actual grid. Vary the rule and cutoff independently when isolating
kernel error. See the [integration theory](kernel-integration.md) for
the optional leading tail.

Coordinates and coefficients can use Float32 or Float64 in the modern
electronic solvers. `kernel_type` controls kernel storage separately.
`precision` is the baseline BigFloat working precision in bits for building
the spatial factors. Libxc evaluates in Float64. SCF requires XC energy and
first derivatives. First-order self-consistent response also requires
second derivatives. Use `xc_metadata` to inspect library capabilities.

## Estimate memory and set a workspace limit

Estimate the storage needed for a two-electron DFT calculation on the
molecular grid. Convert the host estimate from bytes to GiB.

```julia
using HKQM: MiB, GiB

estimate = estimate_memory(molecular_grid; method=:dft, electron_count=2)
host_GiB = estimate.bytes.host / GiB
```

This logical estimate excludes runtime pools, prior results and vendor
workspaces. Complex coefficients and first-order response tangents add
field-sized lanes. Set a limit on the local multiplication workspace when
constructing the potential.

```julia
well_energy(x, y, z) = -exp(-(x^2 + y^2 + z^2))
bounded_potential = LocalPotential(well_energy; max_workspace_bytes=16 * MiB)
```

The limit covers local interpolation rules, cached samples and lane
buffers. Projection, Green scratch and XC batches have separate storage.
Use `xc_batch_size` to set the XC batch capacity.

## Transfer a calculation to a device

With AMDGPU or CUDA installed, the array type sets the execution backend.
Continue from the converged `bound_state` and its `hamiltonian` in the
[one-electron example](electronic-structure.md#Define-a-custom-one-electron-Hamiltonian).
Copy that grid and its orbital to the device to seed a two-electron DFT
calculation on the same Hamiltonian. This AMDGPU example explicitly
stages Libxc evaluation on the CPU.

```julia
using AMDGPU
AMDGPU.allowscalar(false)

host_grid = get_elementgrid(bound_state)
device_grid = ElementGridArray(host_grid; array_type=ROCArray)
device_states = get_states(bound_state, device_grid)
```

The orbitals and operator applications use device arrays. CPU Libxc
receives density batches and returns the XC derivatives to the device.

```julia
functional = XCFunctional(:b3lyp; mode=:staged)
device_ks = try
    dft(
        hamiltonian, 2;
        grid=device_grid,
        initial_states=device_states,
        functional,
        shift=-4.5,
        damping=0.7,
    )
finally
    close(functional)
end
```

Native Libxc follows the device array type by default and requires a
compatible device library and a synchronized caller interop callback.
Supply `xc_library=LibxcLibrary(path; prototype, interop)` or construct the
functional in `mode=:native`. Missing native configuration raises an error.
CPU-resident calculations with only Green operations offloaded are deferred.
See the [example commands](https://github.com/tjjarvinen/HKQM.jl/tree/master/examples).
