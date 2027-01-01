# Getting started

Run a Gaussian-source comparison from the package root.

```sh
julia --project examples/poisson-helmholtz.jl
```

The Coulomb test uses a normalized Gaussian source and the analytic
potential ``\operatorname{erf}(\sqrt\alpha r)/r``. The screened test
chooses ``u=e^{-\alpha r^2}`` and uses ``(-\Delta+k^2)u/(4\pi)`` as its
source. Each test reports a maximum nodal error and a relative weighted
error against the corresponding free-space result.

## Build a Lobatto grid

In a Julia session started with the package environment, import the modern
grid and field interfaces. Use an 8-bohr **full side length** and two
elements along each axis.

```julia
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

grid = ElementGridSymmetricBox(8u"bohr"; nelements=2, npoints=7)
size(grid)
```

Seven nodes per element give degree six. Neighboring Lobatto elements
share their interface coefficient, so `size(grid)` returns `(13, 13, 13)`.

## Sample a scalar source and apply the kernels

A field callback receives stripped native coordinates. Here `x`, `y`, and
`z` are numbers in bohr. Attach the source units when you construct the
field, then use the same source to see how screening changes the potential.

```julia
gaussian(x, y, z) = exp(-(x^2 + y^2 + z^2))
source = ScalarField(grid, gaussian; unit=u"bohr^-3")

source_integral = integrate(source)
coulomb = apply_poisson(source)
screened = apply_helmholtz(source, 1.2u"bohr^-1")
```

Both potentials have units of inverse bohr. The second uses a screening
wavenumber of 1.2 inverse bohr. A scalar field has one coefficient per
node. A vector field, such as `gradient(source)`, has three compatible
components.

## Normalize a trial state

Use a broader Gaussian for the trial orbital. `normalize!` scales the
coefficients so the overlap with itself is approximately one in the
active mass metric.

```julia
trial_orbital(x, y, z) = exp(-(x^2 + y^2 + z^2) / 2)
orbital = QuantumState(grid, trial_orbital)

normalize!(orbital)
overlap = braket(orbital, orbital)
```

A scalar-field product combines point samples. Applying
`LocalPotential(energy_field) * orbital` projects a local multiplication
into the trial space. A local potential can take a callable or a sampled
energy-valued `ScalarField`. In the sampled case the operator interpolates
the supplied element values onto its quadrature nodes. See the
[Galerkin theory](galerkin-kernels.md) for load and projection conventions.

## Try nonuniform elements

Use explicit boundaries to place narrower elements around the origin.
The same axis can be reused in all three directions.

```julia
boundaries = ElementVector(-6u"bohr", -2u"bohr", 0u"bohr", 2u"bohr", 6u"bohr")
axis = ElementGridVectorLobatto(boundaries, 7)
nonuniform_grid = ElementGridArray(axis, axis, axis)
```

For an isolated AtomsBase geometry use `generate_grid(system)` or the
automatic grid in the [molecular solver](electronic-structure.md).
Check the proposed widths and padding for your orbitals. Use exact mass
(the default) for the weak Galerkin metric. `mass_matrix=:lumped` selects
diagonal nodal quadrature. Coordinate numbers default to Float64, with
separate controls for [construction and storage precision](numerical-settings.md).
