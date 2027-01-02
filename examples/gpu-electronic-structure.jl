using AtomsBase: Atom, isolated_system
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

# Enable one backend block.
# AMD GPU. Install with Pkg.add("AMDGPU").
using AMDGPU
AMDGPU.functional() && !isempty(AMDGPU.devices()) || error("This example requires a functional AMDGPU device")
AMDGPU.allowscalar(false)
array_type = AMDGPU.ROCArray

# NVIDIA GPU. Install with Pkg.add("CUDA").
# Comment out the AMD block and uncomment these lines.
# using CUDA
# CUDA.functional() || error("This example requires a functional CUDA device")
# CUDA.allowscalar(false)
# array_type = CUDA.CuArray

# Intel GPU. Install with Pkg.add("oneAPI").
# Comment out the AMD block and uncomment these lines.
# This Float64 calculation requires an Intel device with double-precision support.
# using oneAPI
# isempty(oneAPI.devices()) && error("This example requires a functional Intel GPU")
# array_type = oneAPI.oneArray

# Define isolated H₂ with a 1.4-bohr bond.
centers = ((0.0, 0.0, -0.7), (0.0, 0.0, 0.7))
molecule = isolated_system([Atom(:H, collect(center) .* u"bohr") for center in centers])

# Use shorter elements around the nuclei and put the grid factors on the device.
edges = ElementVector(-7u"bohr", -3u"bohr", -1u"bohr", 0u"bohr", 1u"bohr", 3u"bohr", 7u"bohr")
axis = ElementGridVectorLobatto(edges, 5)
grid = ElementGridArray(
    axis, axis, axis;
    array_type,
    tail_correction=true,
)

# Combine two Gaussians in phase to seed the bonding orbital on the device.
bonding = [CartesianGaussian(center, 0.5) for center in centers]
initial_states = gaussian_orbitals(grid, (bonding,))

# Stage XC batches through CPU Libxc. The SCF orbitals and operators use the GPU.
functional = XCFunctional(:b3lyp; mode=:staged)
ks = try
    dft(
        molecule;
        grid, initial_states, functional,
        nuclear_potential=Harrison(c=0.4u"bohr"),
        # Solver settings.
        shift=-0.8, damping=0.7,
        # Stop on the orbital residual in hartree.
        residual_tol=2e-5,
        energy_tol=nothing, subspace_tol=nothing, verbosity=0,
        # Set the external-potential and XC quadrature separately.
        local_options=(; quadrature=8),
        xc_quadrature=8,
    )
finally
    close(functional)
end
solver = solver_result(ks)
isconverged(ks) || error("B3LYP stopped with $(solver.status)")
@show total_energy(ks) solver.diagnostics.residual
