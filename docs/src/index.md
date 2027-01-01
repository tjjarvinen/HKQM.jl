# HKQM

HKQM is a Julia research package for electronic structure on three-dimensional
finite-element grids. It uses separable free-space Green's functions for
Poisson and modified Helmholtz equations, with a Galerkin representation of
operators and states. The same grids support custom external potentials,
one-particle bound states, restricted Hartree–Fock, restricted Kohn–Sham
DFT and orbital magnetic currents.

Work in an instantiated package checkout.

```sh
julia --project -e 'using Pkg; Pkg.instantiate()'
julia --project -e 'using Pkg; Pkg.test()'
```

Start with [a Gaussian Green's-function calculation](guide.md), follow the
[H₂ calculation](electronic-structure.md), or use the
[six-center magnetic ring](magnetic-ring.md) for the workflow from an
external Hamiltonian to current response and flux. The
[theory](theory.md) starts from the continuous free-space inverse.

The current electronic solvers require continuous Lobatto grids. They
support closed-shell SCF with LDA, GGA and full-range global hybrids, and
isolated molecular potentials with explicit nuclear regularization.
The examples use the modern `HKQM.HelmholtzKernel` and `HKQM.QuantumSystem`
interfaces. The earlier top-level electronic-structure routines are
still present for legacy calculations. CPU execution needs no device
or plotting package.

[Development reports, reproduction scripts and benchmark data](https://github.com/tjjarvinen/HKQM.jl/tree/master/development)
