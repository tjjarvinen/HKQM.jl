# HKQM.jl

HKQM is a Julia research package for electronic structure on finite-element
grids. It uses separable free-space Green's functions and Galerkin
projection for isolated systems. It supports custom external potentials,
bound states, restricted Hartree–Fock and Kohn–Sham DFT, and orbital
magnetic current densities and response.

![Calculated B3LYP current response for the six-center Gaussian ring](docs/src/assets/gaussian-ring-b3lyp.png)

B3LYP response to a +z field on a 33³ exact-mass Lobatto grid. Orange
markers show the Gaussian wells. The fixed-iteration response passed
the residual check on this grid.

```sh
git clone https://github.com/tjjarvinen/HKQM.jl.git
cd HKQM.jl
julia --project -e 'using Pkg; Pkg.instantiate()'
julia --project examples/poisson-helmholtz.jl
```

- [Getting started](docs/src/guide.md) and [H₂ electronic structure](docs/src/electronic-structure.md)
- [Six-center Gaussian ring current](docs/src/magnetic-ring.md)
- [Green's functions and Galerkin theory](docs/src/theory.md)
- [Runnable examples and optional GPU or plotting setup](examples/)
- [Development reports and benchmark data](development/)

Electronic-structure tutorials import `HKQM.HelmholtzKernel` and
`HKQM.QuantumSystem`. The top-level module still includes older
electronic-structure interfaces and separately exposes plotting and VTK
export. Standard CPU calculations require neither a GPU nor Makie.

HKQM grew out of the [DAGE](https://github.com/dagesundholm/DAGE) work
on numerical orbitals and Helmholtz kernels. [Solala et al., J. Chem. Phys. 146, 084102 (2017)](https://doi.org/10.1063/1.4976557)
