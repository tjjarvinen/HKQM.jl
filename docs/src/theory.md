# Green's functions

## Inverting a linear differential operator

Given a linear differential operator ``L``, the Green's function ``G(\mathbf r,\mathbf r')``
is its response to a point source. It satisfies
``L_{\mathbf r}G(\mathbf r,\mathbf r')=\delta(\mathbf r-\mathbf r')``
with the boundary or asymptotic conditions of the desired inverse.
By linearity, the solution for a general source is
```math
u(\mathbf r)=\int G(\mathbf r,\mathbf r')f(\mathbf r')\,d^3r'.
```
For isolated systems the free-space inverse imposes decay at infinity and
is translationally invariant. HKQM approximates the integral by representing
the source on a finite box. The kernel still describes free space and has
no periodic images. Moving the box walls tests truncation of the source and,
in electronic calculations, the effect of the finite trial space.

## Electrostatics and negative-energy states

In SI, the electrostatic potential of signed charge density ``\rho_q``
obeys ``-\Delta\phi=\rho_q/\epsilon_0``. Since
``-\Delta (1/r)=4\pi\delta``, the potential is
```math
\phi(\mathbf r)=\frac{1}{4\pi\epsilon_0}\int
   \frac{\rho_q(\mathbf r')}{|\mathbf r-\mathbf r'|}\,d^3r'.
```
The electron potential energy is ``-e\phi``. In electronic atomic units the
repulsive Hartree potential energy is the positive ``1/r`` convolution of
electron **number** density. For signed densities in atomic charge units,
HKQM's `electric_potential` reports the potential energy of a positive unit
test charge in hartree.

Let ``a=\hbar^2/(2m)`` and write the Schrödinger equation as
``(-a\Delta+W)\psi=E\psi``, where ``W`` can be a nonlocal action. For
``E<0`` measured relative to a zero exterior potential, set
``k=\sqrt{-E/a}``. The equation becomes ``(-\Delta+k^2)\psi=-W\psi/a``.
The decaying free-space inverse has kernel ``e^{-kr}/(4\pi r)`` and gives
```math
\psi(\mathbf r)=-\frac{m}{2\pi\hbar^2}\int
   \frac{e^{-k|\mathbf r-\mathbf r'|}}{|\mathbf r-\mathbf r'|}
   (W\psi)(\mathbf r')\,d^3r'.
```
The identity uses the physical eigenvalue ``E``. In the
[electronic solver](electronic-theory.md), the same inverse
preconditions a residual at a separate, fixed negative shift. The modified
Helmholtz kernel decays, whereas the positive-energy Helmholtz problem
requires an oscillatory kernel and a radiation condition.

`apply_poisson` and `apply_helmholtz` implement the **positive** ``1/r``
and ``e^{-kr}/r`` convolutions. Applying ``-\Delta`` or ``(-\Delta+k^2)``
to those continuous convolutions gives ``4\pi f``.
`solve_poisson` and `solve_helmholtz` divide by ``4\pi``.
The nodal output has units of the source multiplied by length squared.

## Separating the kernel

Substitution of ``tr`` into the Gaussian integral gives the Coulomb identity.
The screened counterpart follows from
``\int_0^\infty e^{-s^2-b^2/s^2}\,ds=(\sqrt\pi/2)e^{-2b}``
for ``b\ge 0``, with ``s=tr`` and ``b=kr/2``:
```math
\frac{1}{r}=\frac{2}{\sqrt\pi}\int_0^\infty e^{-t^2r^2}\,dt,\qquad
\frac{e^{-kr}}{r}=\frac{2}{\sqrt\pi}\int_0^\infty
        e^{-k^2/(4t^2)}e^{-t^2r^2}\,dt .
```
The screened integral as a function of ``b>0`` has derivative equal to
minus twice itself by the substitution ``u=b/s`` in its derivative.
Its value at ``b=0`` fixes the constant.

For one **shared** ``t``, the spatial Gaussian is the product of three
Cartesian Gaussians. The same spatial factors serve both PDEs and the Yukawa
weight depends only on ``k`` and ``t``. With ``n`` global nodes on each axis
and ``q`` quadrature points, three dense mode contractions per point cost
``O(qn^4)``. A general dense three-dimensional matrix action costs ``O(n^6)``.
The separable factors use ``O(qn^2)`` storage per dense axis and the working
fields use ``O(n^3)``. Rectangular axes have their own contraction dimensions.
These counts cover an action after factor construction and exclude mass
projection and the iterations of an electronic solver.

Separated Green operators also feature in multiresolution electronic structure
and in the double-bubble-and-cube method used by DAGE. See R. J. Harrison
et al., *J. Chem. Phys.* **121**, 11587–11598 (2004), and E. Solala et al.,
*J. Chem. Phys.* **146**, 084102 (2017).
[Multiresolution quantum chemistry](https://doi.org/10.1063/1.1791051) ·
[Optimization of numerical orbitals using the Helmholtz kernel](https://doi.org/10.1063/1.4976557)
