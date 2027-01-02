# HKQM.jl

[![Documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://tjjarvinen.github.io/HKQM.jl/dev/)
[![CI](https://github.com/tjjarvinen/HKQM.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/tjjarvinen/HKQM.jl/actions/workflows/ci.yml)

HKQM (Helmholtz Kernel Quantum Mechanics) is a Julia package for real-space electronic structure using Green's functions and finite-element bases. It provides Poisson and modified Helmholtz operations, states, fields and operator algebra. Solve one-electron, restricted Hartree–Fock and restricted DFT problems for custom Hamiltonians or isolated atoms and molecules, and compute magnetic response. Calculations use CPU arrays or supported GPU arrays, with explicit choices for GPU exchange–correlation evaluation.

HKQM grew out of the [DAGE project](https://github.com/dagesundholm/DAGE) on numerical orbitals and Helmholtz kernels. [Solala et al., J. Chem. Phys. 146, 084102 (2017)](https://doi.org/10.1063/1.4976557)

## Install

In your Julia project environment, add HKQM and the units packages used below.

```julia
using Pkg
Pkg.add(url="https://github.com/tjjarvinen/HKQM.jl.git")
Pkg.add(["Unitful", "UnitfulAtomic"])
```

## Solve a Schrödinger equation

A smooth attractive Gaussian well supports a bound state. The negative shift sets the numerical preconditioner. The reported orbital energy comes from the solved Hamiltonian.

```julia
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

# Manual grid definition
grid = ElementGridSymmetricBox(10u"bohr"; nelements=4, npoints=7)

# Function for potential energy
well(x, y, z) = -5 * exp(-(0.5x^2 + 0.6y^2 + 0.7z^2))

hamiltonian = HamiltonOperator(LocalPotential(well))

# Define intitial state
seed = QuantumState(grid, (x, y, z) -> exp(-0.6 * (x^2 + y^2 + z^2)))

result = eigensolve(
    hamiltonian, 1; # Hamiltonian and number of states solved
    grid,
    initial_states=seed,
    # Solver settings
    shift=-4.5, damping=0.7,
    # Final solution treshold
    residual_tol=2e-6,
    # ignore energy and eigen vector subspace
    # from solution treshold
    energy_tol=nothing, subspace_tol=nothing,
    verbosity=0
)
isconverged(result) || error("Eigensolve stopped with $(result.status)")
@show only(orbital_energies(result)) only(result.diagnostics.differential_residuals)
```

## Calculate H₂ with restricted Hartree–Fock

Install the optional geometry package with `Pkg.add("AtomsSystems")` in the same environment. The two hydrogens are 0.74 Å apart. Harrison regularization smooths the nuclear attraction, so the energy depends on the smoothing width and the grid.

```julia
using AtomsSystems
using HKQM.QuantumSystem
using Unitful, UnitfulAtomic


molecule = generic_system"""
    H     0.0   0.0   0.37
    H     0.0   0.0   -0.37
"""

hf = rhf(
    molecule;
    # Nuclear potential definition, with parameter for accuracy.
    nuclear_potential=Harrison(c=0.4u"bohr"),
    # Grid parameters. Element width is 1Å with 5 points per element.
    # 3Å extra badding is added around the molecule. 
    grid_options=(; target_width=1u"Å", padding=3u"Å", npoints=5),
    shift=-0.8, damping=0.7, residual_tol=2e-5,
    energy_tol=nothing, subspace_tol=nothing, verbosity=1,
    # Local potential (electron-nuclear potential) specific options
    local_options=(; quadrature=8)
)
solver = solver_result(hf)
isconverged(hf) || error("RHF stopped with $(solver.status)")
@show total_energy(hf) solver.diagnostics.residual
```

The [published manual](https://tjjarvinen.github.io/HKQM.jl/dev/) covers grid and solver settings, results, magnetic calculations and the Galerkin method.
