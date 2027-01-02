# Magnetic response theory

The field-free Galerkin and SCF equations determine orbitals and
densities. To compute induced currents, introduce a vector potential
in the kinetic action and differentiate the resulting self-consistent
solution along a specified magnetic perturbation.

## Couple the electron to a vector potential

Take the electron's signed charge as ``q=-e`` and its canonical momentum
as ``\mathbf p=-i\hbar\nabla``. For a real vector potential
``\mathbf A``, the one-particle Hamiltonian is
```math
\begin{aligned}
H[\mathbf A]&=\frac{(\mathbf p-q\mathbf A)^2}{2m}+V\\
 &=H[0]-\frac{q}{2m}(\mathbf p\cdot\mathbf A+\mathbf A\cdot\mathbf p)
        +\frac{q^2}{2m}|\mathbf A|^2.
\end{aligned}
```
Differentiation and multiplication generally do not commute. The first
linear term differentiates the potential as well as the orbital. In the
weak form, both orderings follow from pairing the kinetic momenta of the
test and trial functions.
```math
K_{ij}[\mathbf A]=\frac{1}{2m}\int
 [(\mathbf p-q\mathbf A)B_i]^*
 \cdot[(\mathbf p-q\mathbf A)B_j]\,d^3r .
```
Assemble these element integrals before applying mass projection. The
solver includes the magnetic terms in the residual and retains the
field-free shifted kinetic inverse as its preconditioner.

For a uniform field the symmetric gauge at origin ``\mathbf r_0`` is
```math
\mathbf A(\mathbf r)=\tfrac12\mathbf B\times(\mathbf r-\mathbf r_0).
```
A gauge change ``\mathbf A\mapsto\mathbf A+\nabla\chi`` transforms
the orbital by ``\phi\mapsto e^{iq\chi/\hbar}\phi``. In the continuum,
this follows because acting with the transformed kinetic momentum on
the transformed orbital cancels the phase gradient. A finite basis
approximates the two orbital representations with different errors.

## Differentiate the converged branch

A finite-field solve gives the state and current at one specified field.
For response, choose a reference field and a direction and write
```math
\mathbf B(\lambda)=\mathbf B_0+\lambda\mathbf d .
```
Start with a converged reference at ``\lambda=0`` and orbital tangents
initialized to zero. ForwardDiff propagates the primal and tangent parts
through a fixed number of residual updates and metric orthonormalizations.
For restricted SCF the differentiated map includes Hartree, exchange
and XC. A GGA depends on density and its gradient. Its operator already
uses first energy derivatives, so differentiating it calls for second
derivatives.

The tangent of a finite iteration sequence approximates the tangent of
the self-consistent solution. Check the residuals of the primal and
linearized equations, and verify that increasing the response count
stabilizes properties. This method differentiates a fixed iteration
map with fixed shifts and damping. Adaptive stopping decisions are
outside that map. Independent comparisons use converged finite-field
calculations on the same grid at several central difference step sizes.

## Convert orbitals into charge current

Each occupied orbital carries charge times the velocity associated with
its kinetic momentum. For occupation ``f_i`` and number density
``\rho=\sum_i f_i|\phi_i|^2``, the charge current is
```math
\mathbf j=
 \frac{q\hbar}{m}\sum_i f_i\operatorname{Im}(\phi_i^*\nabla\phi_i)
 -\frac{q^2}{m}\rho\,\mathbf A.
```
With restricted spatial orbitals ``f_i=2``. The two terms are projected
as weak loads and converted to coefficients in the active mass metric.
They are commonly called paramagnetic and diamagnetic. The phase change
under a gauge shift adds ``q\rho\nabla\chi/\hbar`` to the sum of
imaginary gradient products. The corresponding change in the first
term cancels the change in the second. The continuum total is gauge
invariant, while these two contributions depend on the gauge. Individual
orbital contributions also depend on rotations of the occupied space.

A finite-field current has dimensions of current per area. A unit-direction
derivative adds an inverse-field dimension. For a chosen unit normal
``\mathbf n``, integrate the signed trace through a surface ``S``.
```math
\Phi=\int_S \mathbf j\cdot\mathbf n\,dS .
```
The response flux can therefore be expressed in nA/T. Its sign refers to
the surface normal. Local circulation instead uses the projection onto
the azimuthal unit vector about an axis. A negative azimuthal projection
about a positive field axis is locally diatropic. A sign split of the
normal trace at quadrature points gives positive and negative contributions
to one flux. Continuity applies to the total current.

The orbital magnetic moment about ``\mathbf r_0`` is
```math
\mathbf m=\tfrac12\int(\mathbf r-\mathbf r_0)\times\mathbf j\,d^3r .
```
Its directional derivative gives the action of the magnetizability tensor
in the chosen field direction.

## Numerical diagnostics

The stationary continuum current obeys continuity. For the discrete
field, monitor the norm and maximum of its nodal divergence using the
averaged element derivative traces. Continuity, orbital convergence and
response residuals test different parts of the calculation. Gauge-origin
checks and refinement can expose finite-basis effects even for an
accurately solved iteration. The flux calculation integrates element face
traces, while plotted arrows and streamlines interpolate nodal data.
See [Magnetic calculations](@ref) for the corresponding operations.

For molecular applications and interpretation see
[Sundholm, Fliegl and Berger, WIREs Comput. Mol. Sci. 6, 639–678 (2016)](https://doi.org/10.1002/wcms.1270).
