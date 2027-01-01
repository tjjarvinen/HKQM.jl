# HKQM

HKQM solves real-space problems on three-dimensional finite-element grids.
It uses free-space Green's functions for the Poisson and modified Helmholtz
equations and a Galerkin basis to represent fields, states and operators.
You can define a custom Hamiltonian, solve for bound states, run restricted
Hartree–Fock or Kohn–Sham DFT on isolated geometries, and calculate orbital
magnetic response.

The electronic solvers use continuous Lobatto grids. Molecular calculations
use regularized nuclear attraction. Restricted DFT supports LDA, GGA and
full-range global hybrids. The standard installation runs on the CPU.
GPU calculations require a compatible array backend, and plotting requires
a Makie backend.

## Installation

Open Julia in your own project directory with `julia --project=.` and add
the package and the units libraries used in this manual.

```julia
using Pkg
Pkg.add(url="https://github.com/tjjarvinen/HKQM.jl.git")
Pkg.add(["Unitful", "UnitfulAtomic"])
```

Add `Pkg.add("AtomsBase")` for the molecular snippets and standalone H₂
example. The repository README uses the optional geometry builder
AtomsSystems, available with `Pkg.add("AtomsSystems")`.

Import `HKQM.HelmholtzKernel` and `HKQM.QuantumSystem` for the Galerkin API.
The top-level `HKQM` namespace also exports older interfaces with overlapping
names. Import top-level functions individually when using plotting or export.

Start with [Getting started](@ref) for grids and operators, then see
[Electronic structure](@ref) or [Magnetic calculations](@ref) for complete
workflows. [Numerical settings](@ref) explains how to check accuracy and plan
resources. The [Green's functions](@ref green-functions) chapter begins the
derivation of the method, and [Examples](@ref) links to downloadable scripts.
