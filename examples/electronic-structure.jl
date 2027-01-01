using AtomsBase: Atom, isolated_system
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

centers = ((0.0, 0.0, -0.7), (0.0, 0.0, 0.7))
molecule = isolated_system([Atom(:H, collect(center) .* u"bohr") for center in centers])

# Shorter central elements resolve the smoothed nuclear wells.
edges = ElementVector(-7u"bohr", -3u"bohr", -1u"bohr", 0u"bohr", 1u"bohr", 3u"bohr", 7u"bohr")
axis = ElementGridVectorLobatto(edges, 5)
grid = ElementGridArray(axis, axis, axis; tail_correction=true)
model = Harrison(c=0.4u"bohr")

bonding = [CartesianGaussian(center, 0.5) for center in centers]
initial_states = gaussian_orbitals(grid, (bonding,))
settings = (; grid, nuclear_potential=model, shift=-0.8, damping=0.7,
            residual_tol=2e-5, energy_tol=nothing, subspace_tol=nothing,
            local_options=(; quadrature=8), verbosity=0)

hf = rhf(molecule; initial_states, settings...)
isconverged(hf) || error("RHF stopped with $(solver_result(hf).status)")

# Reuse the occupied HF orbital on the same grid.
ks = dft(molecule; initial_states=hf, functional=:b3lyp, xc_quadrature=8, settings...)
isconverged(ks) || error("B3LYP stopped with $(solver_result(ks).status)")

for (method, result) in (("RHF", hf), ("B3LYP", ks))
    println(method)
    @show solver_result(result).diagnostics.residual
    @show orbital_energies(result) electronic_energy(result) total_energy(result)
end
@show integrate(electron_density(ks))
