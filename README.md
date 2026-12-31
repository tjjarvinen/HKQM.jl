# HKQM (Helmholtz Kernel Quantum Mechanics)

| **Documentation**                                                               | **Build Status**                                                                                |
|:-------------------------------------------------------------------------------:|:-----------------------------------------------------------------------------------------------:|
| [![][docs-dev-img]][docs-dev-url] | [![][CI-img]][CI-url] [![][codecov-img]][codecov-url] |


HKQM solves isolated quantum-mechanical problems on Cartesian spectral
element grids. The `HKQM.HelmholtzKernel` submodule provides positive
Coulomb and Yukawa Galerkin operators with configurable auxiliary integration
and exact or lumped projection. The `HKQM.QuantumSystem` submodule provides
a block Schrödinger solver for fixed Hermitian Hamiltonians on Lobatto
grids. It accepts trial states for the desired bound subspace and reports
Ritz energies, residuals and convergence status. The same submodule provides
restricted Hartree–Fock for closed-shell electrons in a generic local
external potential, with exact or lumped projection and two selectable SCF
strategies. See the [RHF guide](docs/src/hartree-fock.md) and
[Milestone 3 report](docs/src/milestone3-results.md).

See the [bound-state guide](docs/src/bound-states.md) for examples and the
[Milestone 2 report](docs/src/milestone2-results.md) for fixed-grid accuracy
and convergence measurements. The solver targets localized, decaying states.
Accuracy depends on the basis, finite box, potential quadrature and initial
subspace. Isolated atoms and small molecules can be supplied through AtomsBase
with an automatic or explicit grid and a Harrison, Gygi or Gaussian nuclear model. See the
[isolated-system guide](docs/src/isolated-systems.md),
[runnable H and H₂ example](examples/isolated-electronic-structure.jl), and
[Milestone 4 results](docs/src/milestone4-results.md).
Spin-restricted LDA, GGA and global hybrid-GGA use Libxc with the same SCF
strategies. The fixed-state API exposes semilocal energy, weak potential
actions and ForwardDiff derivatives through third order where the loaded
Libxc supports them. See the [DFT guide](docs/src/density-functional-theory.md),
[He and H₂ example](examples/isolated-dft.jl) and
[Milestone 5 results](docs/src/milestone5-results.md). Magnetic response and GPU execution are available through the modern
submodules. See the [API and migration guide](docs/src/milestone8-api.md) and
[visualization and ParaView export](docs/src/visualization.md).

## Background

The code is based on earlier Fortran code [DAGE](https://github.com/dagesundholm/DAGE) described in [chem.phys. 146, 084102 (2017)](http://dx.doi.org/10.1063/1.4976557).

The Julia implementation supports operator algebra and forward-mode differentiation of numerical operator actions.

## Development Plan

The aim is to run this code on [LUMI](https://www.lumi-supercomputer.eu/) supercomputer.

The plan is that the program is functional with DFT using pseudopotentials.

Later on we will add support for all electron calculations with [Bubbles](http://dx.doi.org/10.1021/acs.jctc.8b00456) framework.

## How Does it Work

The Coulomb and Yukawa kernels are represented by a one-dimensional
auxiliary integral of separable Gaussians. Precomputed Galerkin factors turn
each Gaussian term into three axis contractions. Lobatto elements share
endpoint coefficients and supply the continuous basis used by the
Schrödinger solver. Legendre elements remain available for Green's function
integration and independent numerical comparisons.

[CI-img]: https://github.com/tjjarvinen/HKQM.jl/workflows/CI/badge.svg
[CI-url]: https://github.com/tjjarvinen/HKQM.jl/actions?query=workflow%3ACI

[codecov-img]: https://codecov.io/gh/tjjarvinen/HKQM.jl/branch/master/graph/badge.svg
[codecov-url]: https://codecov.io/gh/tjjarvinen/HKQM.jl

[docs-dev-img]: https://img.shields.io/badge/docs-dev-blue.svg
[docs-dev-url]: https://tjjarvinen.github.io/HKQM.jl/dev/
