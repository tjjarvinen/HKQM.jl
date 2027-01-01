using AMDGPU
using AtomsBase: Atom, isolated_system
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

AMDGPU.functional() && !isempty(AMDGPU.devices()) || error("This example requires a functional AMDGPU device")
AMDGPU.allowscalar(false)

centers = ((0.0, 0.0, -0.7), (0.0, 0.0, 0.7))
molecule = isolated_system([Atom(:H, collect(center) .* u"bohr") for center in centers])
edges = ElementVector(-7u"bohr", -3u"bohr", -1u"bohr", 0u"bohr", 1u"bohr", 3u"bohr", 7u"bohr")
axis = ElementGridVectorLobatto(edges, 5)
grid = ElementGridArray(axis, axis, axis; array_type=ROCArray, tail_correction=true)
bonding = [CartesianGaussian(center, 0.5) for center in centers]
initial_states = gaussian_orbitals(grid, (bonding,))

# Stage only XC batches through CPU Libxc. The SCF orbitals and operators use the GPU.
functional = XCFunctional(:b3lyp; mode=:staged)
ks = try
    dft(molecule; grid, initial_states, functional, nuclear_potential=Harrison(c=0.4u"bohr"),
        shift=-0.8, damping=0.7, residual_tol=2e-5, energy_tol=nothing,
        subspace_tol=nothing, local_options=(; quadrature=8), xc_quadrature=8, verbosity=0)
finally
    close(functional)
end
solver = solver_result(ks)
isconverged(ks) || error("B3LYP stopped with $(solver.status)")
@show total_energy(ks) solver.diagnostics.residual
