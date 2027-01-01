# %% [markdown]
# # Restricted electronic structure of H₂
#
# Solve the same regularized molecule with restricted Hartree–Fock and
# B3LYP. Use the converged HF orbital as the starting point for DFT.

# %%
using AtomsBase, HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

# %% [markdown]
# ## Inspect a restricted result
#
# Each occupied spatial orbital contributes two electrons. The molecular
# total adds point nuclear repulsion to the electronic energy. The residual
# and termination status tell us whether the result is ready to use.

# %%
function describe_molecule(result)
    solver = solver_result(result)
    println(solver)
    println("  Residual: ", solver.diagnostics.residual)
    println("  Orbital energies: ", orbital_energies(result))
    println("  Occupations: ", fill(2, length(get_states(result))))
    println("  Electronic energy: ", electronic_energy(result))
    println("  Molecular total energy: ", total_energy(result))
    isconverged(result) || error("restricted calculation terminated with $(solver.status)")
end

# %% [markdown]
# ## Build the molecule and solve the two SCF problems
#
# A 1.4-bohr bond places the nuclei inside the two narrow central elements.
# Harrison regularization smooths the nuclear attraction so that the
# polynomial basis can resolve it. Refining this grid tests the chosen
# regularized Hamiltonian. Approaching the point-nucleus limit also
# requires changing the regularization width.

# %%
function hydrogen_molecule(;
    array_type=Array,
    functional=:b3lyp,
    xc_library=nothing,
    edges=(-7.0, -3.0, -1.0, 0.0, 1.0, 3.0, 7.0),
    npoints=5,
)
    centers = ((0.0, 0.0, -0.7), (0.0, 0.0, 0.7))
    atoms = [Atom(:H, collect(center) .* u"bohr") for center in centers]
    molecule = isolated_system(atoms)

    boundaries = ElementVector((edges .* u"bohr")...)
    axis = ElementGridVectorLobatto(boundaries, npoints)
    grid = ElementGridArray(axis, axis, axis; array_type, tail_correction=true)

    # An in-phase combination of the two Gaussians seeds the bonding orbital.
    bonding = map(center -> CartesianGaussian(center, 0.5), centers)
    initial_states = gaussian_orbitals(grid, (bonding,))

    # Use the same numerical controls for HF and DFT. Stop on the orbital
    # residual and evaluate the weak nuclear and XC terms with eight
    # quadrature points per element axis.
    settings = (;
        grid,
        nuclear_potential=Harrison(c=0.4u"bohr"),
        shift=-0.8,
        damping=0.7,
        verbosity=0,
        energy_tol=nothing,
        subspace_tol=nothing,
        residual_tol=2e-5,
        local_options=(; quadrature=8),
    )

    hf = rhf(molecule; initial_states, settings...)
    describe_molecule(hf)

    # The HF result supplies an occupied state on the same grid.
    ks = dft(
        molecule; initial_states=hf, functional, xc_library, xc_quadrature=8, settings...
    )
    describe_molecule(ks)

    # The integral of the number density should recover the two electrons.
    density = electron_density(ks)
    println("Integrated electron density: ", integrate(density))
    return (; hf, ks, density)
end

# %% [markdown]
# ## Use the converged result
#
# In a Julia session, call `result = hydrogen_molecule()`. Extract the
# occupied KS orbital with `only(get_states(result.ks))`. The operator
# returned by `kohn_sham_operator(result.ks)` uses that converged density
# and can act on compatible trial states.

# %%
if abspath(PROGRAM_FILE) == @__FILE__
    hydrogen_molecule()
end
