# Electronic structure

## Define a custom one-electron Hamiltonian

The potential takes coordinates in bohr and returns the electron potential
energy in hartree. Use a centered, even Gaussian to seed the expected
ground-state symmetry.

```julia
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

grid = ElementGridSymmetricBox(10u"bohr"; nelements=4, npoints=7)

well(x, y, z) = -5 * exp(-(0.5x^2 + 0.6y^2 + 0.7z^2))
hamiltonian = HamiltonOperator(LocalPotential(well))

guess = CartesianGaussian((0, 0, 0), 0.6)
initial_states = gaussian_orbitals(grid, (guess,))
```

## Solve for one bound state

Request one eigenstate and stop on the differential residual for this
example. The negative shift configures the numerical resolvent. Check
convergence and inspect the orbital energy before using the state.

```julia
bound_state = eigensolve(
    hamiltonian, 1;
    grid,
    initial_states,
    shift=-4.5,
    damping=0.7,
    residual_tol=2e-6,
    energy_tol=nothing,
    subspace_tol=nothing,
    verbosity=0,
)

isconverged(bound_state) || error("One-electron solve terminated with $(bound_state.status)")
orbital_energy = only(orbital_energies(bound_state))
```

The second argument to `eigensolve` counts eigenstates. In RHF and DFT it
counts electrons, so six electrons require three doubly occupied spatial
orbitals. Choose trial states that span the intended symmetry sectors.
Within each sector, test binding and the stability of energies under
grid refinement.

## H₂ with RHF and B3LYP

Run the H₂ lesson from the package root. It uses a 1.4-bohr bond,
a Harrison nuclear potential of width 0.4 bohr, and narrower elements
near the nuclei. The script starts B3LYP from the converged HF orbital.

```sh
julia --project examples/electronic-structure.jl
```

To inspect the calculation interactively, run these blocks in order
from the package root. The helper checks convergence for both methods.

```julia
include("examples/electronic-structure.jl")
molecule_result = hydrogen_molecule()
hf = molecule_result.hf
ks = molecule_result.ks
```

Compare the KS orbital energy with the electronic and molecular total
energies. These are different quantities. Each molecular total includes
+1/1.4 hartree of point nuclear repulsion. The custom external-potential
model has only an electronic energy.

```julia
solver = solver_result(ks)
convergence = (; status=solver.status, residual=solver.diagnostics.residual)
energies = (;
    orbital=only(orbital_energies(ks)),
    electronic=electronic_energy(ks),
    molecular=total_energy(ks),
)

electron_count = integrate(molecule_result.density)
(; convergence, energies, electron_count)
```

The density integral is approximately two because each restricted spatial
orbital has occupation two. The molecular totals are approximately
−1.13176 hartree (RHF) and −1.17865 hartree (B3LYP) for this regularized
model. Point-nucleus and basis-limit accuracy require separate checks.

Finally, extract the frozen KS operator and apply it to a compatible
orbital. It uses the occupied block and settings from the converged
calculation. Extract the corresponding HF operator the same way.

```julia
occupied_orbital = only(get_states(ks))
frozen_ks = kohn_sham_operator(ks)
ks_image = frozen_ks * occupied_orbital

frozen_hf = fock_operator(hf)
```

See the [electronic structure theory](electronic-theory.md) for nuclear
models and SCF operator construction.
