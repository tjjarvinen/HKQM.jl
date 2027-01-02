using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

# Six electrons in a model external potential, with no explicit nuclei.
method = :b3lyp # Also try :rhf or :blyp.
box = 12u"bohr"
# Four nine-node elements along each axis give 33³ distinct nodes.
grid = ElementGridSymmetricBox(
    Float64, box;
    nelements=4, npoints=9,
    mass_matrix=:exact,
    # Auxiliary quadrature for the Green kernel.
    tgrid=default_auxiliary_grid(Float64), tail_correction=true,
)

# Define the external potential from six Gaussian wells in the xy plane.
angles = 2π .* (0:5) ./ 6
centers = [(2.2 * cos(θ), 2.2 * sin(θ), 0.0) for θ in angles]
function ring_potential(x, y, z)
    -5 * sum(centers) do (cx, cy, cz)
        exp(-(0.65 * (x - cx)^2 + 0.65 * (y - cy)^2 + 0.85 * (z - cz)^2))
    end
end
hamiltonian = HamiltonOperator(LocalPotential(ring_potential))

# Seed the three occupied orbitals with the constant and first angular harmonics.
combinations = map((ones(6), cos.(angles), sin.(angles))) do weights
    [CartesianGaussian(center, 0.75; coefficient) for
     (center, coefficient) in zip(centers, weights)]
end
initial_states = gaussian_orbitals(grid, combinations)
# Use the same field-free SCF settings for HF and DFT.
scf = (;
    grid, initial_states,
    # Solver settings.
    shift=-4.5, damping=0.45, maxiter=500,
    # Stop on the orbital residual in hartree.
    residual_tol=2e-7,
    energy_tol=nothing, subspace_tol=nothing, verbosity=0,
)

# Six electrons occupy three spatial orbitals.
reference = if method === :rhf
    rhf(hamiltonian, 6; scf...)
else
    dft(hamiltonian, 6; functional=method, scf...)
end

# Check convergence and binding before calculating the response.
println((; reference.status, reference.iterations, reference.diagnostics.residual))
isconverged(reference) || error("Field-free SCF failed to converge")
energies = orbital_energies(reference)
all(<(0u"hartree"), energies) || error("The occupied subspace contains an unbound orbital")
println((; electronic_energy=electronic_energy(reference), energies,
         occupations=fill(2, length(get_states(reference)))))

# Differentiate along +z about the center of the ring.
response = uniform_magnetic_response(
    reference;
    direction=(0, 0, 1), origin=(0, 0, 0),
    # Fixed response sweeps and update settings.
    iterations=105, shift=-3, damping=0.55,
)
final = last(response.history)
println(final)
max(final.primal_residual, final.tangent_residual) <= 2e-6 ||
    error("The magnetic response failed the residual check")

# The +y normal on this half-plane measures negative flux for clockwise flow.
current = current_response(response)
half_plane = ((0u"bohr", box / 2), (-box / 2, box / 2))
flux = current_flux(
    current;
    axis=:y, position=0u"bohr", ranges=half_plane,
)
println((; flux=uconvert(u"nA/T", flux), continuity=current_continuity(current),
         magnetizability_column=magnetizability(response)))

# Optional visualization and export of the residual-checked pilot calculation.
# using CairoMakie
# using HKQM: plot_current, export_vtk
# figure, _, _ = plot_current(current; circulation=:signed, centers)
# save("ring-current.png", figure)
# export_vtk("ring-current.vtr"; fields=(; response=current, density=electron_density(reference)))
