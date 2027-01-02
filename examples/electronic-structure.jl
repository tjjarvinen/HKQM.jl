using AtomsBase: Atom, isolated_system
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

# Define isolated H₂ with a 1.4-bohr bond.
centers = ((0.0, 0.0, -0.7), (0.0, 0.0, 0.7))
molecule = isolated_system([Atom(:H, collect(center) .* u"bohr") for center in centers])

# Use shorter elements around the nuclei to resolve the smoothed attraction.
edges = ElementVector(-7u"bohr", -3u"bohr", -1u"bohr", 0u"bohr", 1u"bohr", 3u"bohr", 7u"bohr")
axis = ElementGridVectorLobatto(edges, 5)
grid = ElementGridArray(axis, axis, axis; tail_correction=true)

# Combine two Gaussians in phase to seed the bonding orbital.
bonding = [CartesianGaussian(center, 0.5) for center in centers]
initial_states = gaussian_orbitals(grid, (bonding,))

# Share the grid, nuclear model and convergence settings between RHF and DFT.
settings = (;
    grid,
    nuclear_potential=Harrison(c=0.4u"bohr"),
    # Solver settings.
    shift=-0.8, damping=0.7,
    # Stop on the orbital residual in hartree.
    residual_tol=2e-5,
    energy_tol=nothing, subspace_tol=nothing, verbosity=0,
    # Quadrature for the local potential, including nuclear attraction.
    local_options=(; quadrature=8),
)
hf = rhf(
    molecule;
    initial_states,
    settings...,
)
isconverged(hf) || error("RHF stopped with $(solver_result(hf).status)")

# Reuse the converged HF orbital as the starting point for B3LYP.
ks = dft(
    molecule;
    initial_states=hf,
    functional=:b3lyp,
    # Exchange–correlation quadrature is set separately.
    xc_quadrature=8,
    settings...,
)
isconverged(ks) || error("B3LYP stopped with $(solver_result(ks).status)")

# The molecular total includes nuclear repulsion. The density integrates to two.
for (method, result) in (("RHF", hf), ("B3LYP", ks))
    println(method)
    @show solver_result(result).diagnostics.residual
    @show orbital_energies(result) electronic_energy(result) total_energy(result)
end
@show integrate(electron_density(ks))
