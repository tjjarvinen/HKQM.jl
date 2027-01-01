# Magnetic response theory

## Minimal coupling on the grid

Use the signed charge ``q=-e`` for the electron and
``\mathbf p=-i\hbar\nabla``. For general real ``\mathbf A`` the magnetic
Hamiltonian and expansion are
```math
 H[\mathbf A]=\frac{(\mathbf p-q\mathbf A)^2}{2m}+V
   =H[0]-\frac{q}{2m}(\mathbf p\cdot\mathbf A+\mathbf A\cdot\mathbf p)
     +\frac{q^2}{2m}\mathbf A^2 .
```
The two linear terms order multiplication and differentiation differently.
Pairing the covariant derivatives of test and trial functions in the
quadratic kinetic form accounts for both terms, including
``\nabla\cdot\mathbf A`` in the expanded strong form. The weak magnetic
load is assembled by element quadrature and projected using the active
metric. Its sign for an electron corresponds to kinetic momentum
``\mathbf p+e\mathbf A``. Keep the field-free resolvent and include the
magnetic terms in the residual.

For a uniform field use ``\mathbf A=\mathbf B\times(\mathbf r-
\mathbf r_0)/2``. Analytical vector potentials take bohr coordinates and
can have nonzero divergence. Compatible sampled vector fields are also
supported. A gauge shift ``\mathbf A\to\mathbf A+\nabla\chi`` induces
``\phi\to e^{iq\chi/\hbar}\phi``. A finite box and trial space may
represent the rotated phase and the original state with different errors.

## Differentiating the solver

A finite-field solve converges the chosen Hamiltonian at one physical
field. Response computes a directional derivative around a reference field,
usually zero. For ``\mathbf B(\lambda)=\mathbf B_0+\lambda\mathbf d``,
ForwardDiff carries primal values and tangents through a fixed number of
metric-orthonormalized residual updates. This includes the self-consistent
Hartree, exchange and XC action. The XC term uses density and its gradient. The iteration starts with zero orbital
tangents. For a nonzero reference the primal orbitals must first solve
the same field Hamiltonian. `response_states` and `response_energy`
extract orbital and energy information.

Convergence of the field-free reference controls the initial primal
residual. The tangent residual tests the response, and changes in currents
and moments under more iterations test the properties of interest.
The differentiated loop uses fixed shift, damping and iteration count.
It does not differentiate the adaptive stopping decisions of SCF.
A finite-difference comparison requires converged references at both
fields on the same grid and checks dependence on the field step.

## Charge current and properties

With occupations ``f_i`` and ``\rho=\sum_i f_i|\phi_i|^2``, the charge
current before weak projection is
```math
 \mathbf j=\frac{q\hbar}{m}\sum_i f_i\operatorname{Im}
             (\phi_i^*\nabla\phi_i) - \frac{q^2}{m}\rho\mathbf A.
```
Use ``f_i=2`` for restricted spatial orbitals. The code projects both
terms and uses the physical scale of the stored field. The finite-field
current has dimensions of current per area, and a unit-direction
response has an additional inverse-field dimension. Orbital and group
contributions sum with their occupations and depend on the occupied
representation. Individual paramagnetic and diamagnetic terms are
gauge-dependent, with an invariant continuum sum.

An azimuthal projection around the field axis describes local circulation.
Negative values are locally diatropic for positive field along that axis.
The sign split describes local samples and does not define independently
divergence-free currents. Nodal divergence uses the averaged derivative
traces. Norm and maximum divergence diagnose current continuity on the grid.
The orbital moment is ``\tfrac12\int(\mathbf r-\mathbf r_0)\times
\mathbf j\,d^3r`` using the active metric. Its derivative gives a
magnetizability column. Face flux uses the stored element trace and
quadrature over the specified rectangle. The positive and negative parts
split the normal trace at quadrature nodes and can be more sensitive to
resolution than the net flux. Plot and VTK interpolation serve display.
Modern toroidal–poloidal decomposition remains future work.

For molecular applications and interpretation see D. Sundholm, H. Fliegl
and R. J. F. Berger, *WIREs Comput. Mol. Sci.* **6**, 639–678 (2016).
[Calculations of magnetically induced current densities](https://doi.org/10.1002/wcms.1270)
