# Package Guide

## Define Grid for Calculations

Start by defining grid used in calculations

```@example guide
using HKQM.HelmholtzKernel
using HKQM.QuantumSystem
using LinearAlgebra
using Unitful
using UnitfulAtomic

ceg = ElementGridSymmetricBox(5u"Å"; nelements=2, npoints=5)
```

The cubic box has side length 5 Å, with two elements per axis and five
Gauss–Lobatto nodes per element. Adjacent elements share endpoints, giving
9³ distinct grid points.

The grid is also an Array that can be used as one

```@example guide
typeof(ceg) <: AbstractArray
```

```@example guide
size(ceg)
```

```@example guide
eltype(ceg)
```

The values are the x, y and z coordinates in the grid's native length unit, Å.

```@example guide
ceg[1,2,3]
```

## Fields and operators

A field carries data at the grid nodes. A local operator projects
multiplication into the active basis. The position and momentum
constructors return vector operators. Their components act on states.

```@example guide
x = ScalarField(ceg, (x,y,z) -> x; unit=u"Å")
y = ScalarField(ceg, (x,y,z) -> y; unit=u"Å")
z = ScalarField(ceg, (x,y,z) -> z; unit=u"Å")
r² = x*x + y*y + z*z

r = position_operator(ceg)
p = momentum_operator(ceg)
X = ScalarOperator(x)

nothing # hide
```

Multiplying two fields forms a pointwise product. Multiplying two operators
composes their actions. A composition's adjoint reverses that order.

```@example guide
psi = normalize(QuantumState(ceg, (x,y,z) -> exp(-(x*x+y*y+z*z))))
sequential = (X*r[2])*psi
multiply_then_project = ScalarOperator(x*y)*psi
braket(psi, X, psi), braket(psi, X'*X, psi)
```

State algebra and `braket` use the selected mass metric. The bracket
uses the numerical measure in the native coordinate unit. Normalized
coefficients carry no unit. The inverse-volume unit appears on the electron
density, whose integral returns the electron count.

```@example guide
rho = electron_density(psi)
integrate(rho)
```

## Bound states and restricted electronic structure

An ordinary potential callable receives stripped coordinates in the
native grid unit. Select `coordinate_unit` when its formula expects
another unit. The default mass is the electron mass. Set `m` on
`HamiltonOperator` to model another particle.

```@example guide
V = LocalPotential((x,y,z) -> -30exp(-.10*(x*x+y*y+z*z));
                   unit=u"eV", coordinate_unit=u"bohr")
H = HamiltonOperator(V)
result = eigensolve(H, 1; grid=ceg, initial_states=psi,
                    maxiter=20, shift=-1u"hartree", verbosity=0)
orbital_energies(result), result.status
```

Use the requested electron count for closed-shell RHF and DFT.
`initial_states` can accept a compatible result. This example limits
iterations to illustrate restart and result access.

```@example guide
hf = rhf(H, 2; grid=ceg, initial_states=result, maxiter=3, verbosity=0)
ks = dft(H, 2; grid=ceg, initial_states=hf, functional=:lda, maxiter=3, verbosity=0)
electronic_energy(ks), isconverged(ks)
```

## Isolated atoms and molecules

Pass an AtomsBase geometry and an explicit nuclear potential model.
An omitted grid is generated around the original positions.

```@example guide
using AtomsBase

r₁ = [0.37, 0., 0.] .* 1u"Å"
r₂ = [-0.37, 0., 0.] .* 1u"Å"
sys = isolated_system([Atom(:H, r₁), Atom(:H, r₂)])
nuclear = NuclearPotential(sys,Harrison(c=0.26u"bohr"))
h = HamiltonOperator(LocalPotential(nuclear))

nothing # hide
```

## Magnetic field and current

Construct a finite-field Hamiltonian with a uniform magnetic field or
supply a general vector potential. Numeric vector-potential coordinates
are in bohr. Use a converged reference for a response calculation.

```@example guide
Hm = MagneticHamiltonian(H,ceg; magnetic_field=(0u"T",0u"T",100u"T"))
finite_field = eigensolve(Hm,1;grid=ceg,initial_states=result,
                         maxiter=5,verbosity=0)
j = current_density(Hm,finite_field)
```

See [magnetic calculations](magnetic-calculations.md) for the magnetic
sign convention, response and face flux. See [visualization and export](visualization.md)
for Makie plots and ParaView files.
