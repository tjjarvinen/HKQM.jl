# Package Guide

## Define Grid for Calculations

Start by defining grid used in calculations

```@example guide
using HKQM.HelmholtzKernel
using HKQM.QuantumSystem
using LinearAlgebra
using Unitful
using UnitfulAtomic

ceg = ElementGridSymmetricBox(5u"Å", 4, 7)
```

The cubic box has side length 5 Å, with four elements per axis and seven
Gauss–Lobatto nodes per element. Adjacent elements share endpoints, giving
25³ distinct grid points.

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

## Operator algebra

Generate basic operators for the grid

```@example guide
r = position_operator(ceg)
p = momentum_operator(ceg)
```

Operators have units defined with [Unitful.jl](https://github.com/PainterQubits/Unitful.jl) package

```@example guide
unit(r)
```

```@example guide
unit(p)  # missing as it is implied by where it operates
```

```@example guide
dimension(p)  # dimensions of ML/T
```

These operator are vector operator and have length defined

```@example guide
length(r)
```

Individual components can be accessed with indexing

```@example guide
x = r[1]
y = r[2]
z = r[3]

nothing # hide
```

Operators support basic algebra operations

```@example guide
r + r
2 * r
r + [1u"bohr", 2u"Å", 1u"pm"]
r + 1u"bohr"
r / 2
x * y

nothing # hide
```

Units are checked for the operations and operations that
do not make sense are prohibited

```julia
r + p
```

Vector operations are supported

```@example guide
r² = r ⋅ r
l  = r × p

nothing # hide
```

Common functions can be used also

```@example guide
sin(1u"bohr^-1" * x)
exp(-1u"bohr^-2" * r²)

nothing # hide
```

Functions require that the input is unitless

```julia
exp(-r²)
```

## Quantum States

Quantum states can be created from operators

```@example guide
ψ = QuantumState( exp(-2u"bohr^-2" * r²) )
```

States can be normalized

```@example guide
normalize!(ψ) 
```

Complex conjugate can be taken with

```@example guide
ϕ = conj(ψ)
conj!(ψ)

nothing # hide
```

Quantum states have linear algebra defined

```@example guide
2ψ - ψ
```

Inner product can be calculated with `braket` function

```@example guide
braket(ψ, 2ψ) 
```

Operators can be applied to quantum state by multiplication

```@example guide
x * ψ
```

Vector operators return arrays of quantum state

```@example guide
r * ψ
```

Quantum states have units

```@example guide
unit(ψ) 
```

```@example guide
unit( x * ψ ) 
```

Other [Unitful](https://github.com/PainterQubits/Unitful.jl) functions like
`dimension` and `uconvert` are defined also.

Expectational values of operators can be calculated with `braket` funtion

```@example guide
braket(ψ, x, ψ) 
```

## Slater Determinant

Slater determinant is orthonormal set of quantum states

```@example guide
st = SlaterDeterminant([ψ, (1u"bohr^-1"*x)*ψ])
```

Slater determinant is an array of orbitals represented by quantum states

```@example guide
length(st)
```

```@example guide
st[1]
```

## Hamilton Operator

Hamilton operator is a special operator that is needed for Helmholtz Greens function.
To create it you need to create potential energy operator first

```@example guide
V = -30u"eV" * exp(-0.1u"bohr^-2" * r²) 

H = HamiltonOperator(V)
```

Default mass is one electron mass and it can be customized with `m` keyword

```@example guide
H_2me = HamiltonOperator(V; m=2u"me_au")

nothing # hide
```

## Solving Eigen-States of a Hamiltonian

Supply an initial state and choose a negative preconditioning shift.
The trial state can have positive or negative energy.

```@example guide
ψ = QuantumState(exp(-0.2u"bohr^-2" * r²))
result = eigensolve(H, ψ; maxiter=40, shift=-1u"hartree", verbosity=0)
result.energies, result.status
```

Supply one initial state per requested candidate. The solver maintains
block orthogonality and returns sorted Ritz energies.

```@example guide
ψ111 = particle_in_box(ceg, 1, 1, 1)
ψ112 = particle_in_box(ceg, 1, 1, 2)
block = eigensolve(H, [ψ111, ψ112]; maxiter=40, damping=0.6, verbosity=0)
block.energies, block.status
```

See the [bound-state guide](bound-states.md) for symmetry, convergence
criteria and discretization diagnostics.

## Solving Hartree-Fock equation

Hartree-Fock equation can be solver with `scf` command.

```@example guide
V = -100u"eV" * exp(-0.1u"bohr^-2" * r²) 
H = HamiltonOperator(V)

ψ₁ = QuantumState( exp(-0.2u"bohr^-2" * r²) )
ψ₂ = 1u"bohr^-1"*r[1]*QuantumState( exp(-0.2u"bohr^-2" * r²) )
sd = SlaterDeterminant(ψ₁, ψ₂)
```

To check that all eigen-values are negative calculate Fock matrix and look for diagonal values.

```julia
fock_matrix(sd, H)
```

After that you can solve Hartree-Fock equations

```julia
sd1 = scf(sd, H; tol=1E-6, max_iter=10)
```

`tol` is maximum chance in orbital overlap until convergence is
archived. `max_iter` is maximum iterations calculated.

Hartree-Fock energy is calculated by calling `hf_energy`

```julia
hf_energy(sd1, H)
```

Orbital energies can be found from diagonal of Fock matrix

```julia
fock_matrix(sd1, H)
```

Check also that off-diagonal elements are insignificant to make sure
the system real solution has been found.

## Approximate Nuclear Potential

There is an approximation to nuclear potential defined in
[J. Chem. Phys. 121, 11587 (2004)](https://doi.org/10.1063/1.1791051).
It allows approximate electronic structure calculations.

Here is an example for Hydrogen molecule.

Define nuclear positions by an [AtomsBase](https://github.com/JuliaMolSim/AtomsBase.jl) system

```@example guide
using AtomsBase

r₁ = [0.37, 0., 0.] .* 1u"Å"
r₂ = [-0.37, 0., 0.] .* 1u"Å"
sys = isolated_system( [Atom(:H, r₁), Atom(:H, r₂)] )
```

After that create nuclear potential

```@example guide
V = nuclear_potential_harrison_approximation(ceg, sys)
```

and Hamiltonian

```@example guide
H = HamiltonOperator(V)
```

Create initial orbital

```@example guide
ϕ = particle_in_box(ceg, 1,1,1)
ψ = SlaterDeterminant( ϕ )
```

Solve SCF equations

```julia
ψ1 = scf(ψ, H)
```

## Calculations in Magnetic Field

To calculate magnetic field effects on the above
hydrogen molecule, start by defining magnetic field

```@example guide
B = [0., 0., 100.0].*u"T"
A = vector_potential(ceg, B...)
```

After that create a magnetic field Hamiltonian

```@example guide
Hm = HamiltonOperatorMagneticField(V,A)
```

You can then just solve the system like above

```julia
ψm = scf(ψ, Hm)
```

It is a good idea to start form the no magnetic field case.
Because wavefunction is complex in magnetic field and
thus more expensive to calculate. By starting from
no field case you minimize the iterations needed
to solve SCF equations.

```julia
ψm = scf(ψ1, Hm)
```

Magnetic current can be extracted with

```julia
# current for specific orbital
j1 = magnetic_current(ψm[1], Hm)

# total magnetic current
j = magnetic_current(ψm, Hm)

# para magnetic current
jp = para_magnetic_current(ψm)
```

In the future there will be a way to visualize or
export the magnetic current!
