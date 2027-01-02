# [Green's functions](@id green-functions)

## From a point source to a general solution

Consider the three-dimensional equation ``L u=f``. First solve it for a
unit point source at ``\mathbf r'``. The response ``G(\mathbf r,\mathbf r')``
satisfies ``L_{\mathbf r}G=\delta(\mathbf r-\mathbf r')`` and the desired
asymptotic condition. Weight this response by the source at each point
and integrate. Applying the linear operator to that superposition gives
```math
L u(\mathbf r)
 = \int L_{\mathbf r}G(\mathbf r,\mathbf r') f(\mathbf r')\,d^3r'
 = \int \delta(\mathbf r-\mathbf r') f(\mathbf r')\,d^3r'
 = f(\mathbf r).
```

## Poisson and modified Helmholtz equations

For the decaying free-space inverse the response depends on the separation
``R=|\mathbf r-\mathbf r'|``. With an inverse-length parameter ``k\geq 0``,
```math
L_k=-\Delta+k^2,\qquad
G_k(R)=\frac{e^{-kR}}{4\pi R},\qquad
u(\mathbf r)=\int G_k(R)f(\mathbf r')\,d^3r'.
```
Away from the source, the kernel solves the homogeneous equation.
Integrating the flux of ``-\nabla G_k`` over a vanishing sphere around
the source gives one, fixing the sign and factor of ``4\pi``.
The case ``k=0`` is Poisson. A positive ``k`` gives the screened, modified
Helmholtz inverse.

In electrostatics the right-hand side for ``-\Delta\phi`` is signed
charge density divided by the vacuum permittivity. Electron potential
energy is ``-e\phi``. In electronic atomic units the repulsive Hartree
energy is the positive ``1/R`` convolution of electron number density.

The screened inverse also appears in the bound-state Schrödinger
equation. Write ``a=\hbar^2/(2m)>0`` and let ``W`` be the nonkinetic action.
For energy ``E<0`` relative to a zero exterior potential,
```math
(-a\Delta+W)\psi=E\psi
\quad\Longrightarrow\quad
(-\Delta+k^2)\psi=-W\psi/a,\qquad k=\sqrt{-E/a}.
```
Substituting the point response gives
```math
\psi(\mathbf r)=-\frac{1}{4\pi a}\int
          \frac{e^{-kR}}{R}(W\psi)(\mathbf r')\,d^3r'.
```
Here the physical eigenvalue sets the range. The
[electronic solver](@ref "Electronic structure theory") instead evaluates
the inverse for a separate, fixed negative shift when preconditioning a
residual.

## Separate space with one shared parameter

The Coulomb integral follows by rescaling the ordinary Gaussian integral
with ``s=tR``. For the screened kernel insert a weight that depends on
``k`` and the auxiliary inverse length ``t``.
```math
\frac{e^{-kR}}{R}=\frac{2}{\sqrt\pi}\int_0^\infty
 e^{-k^2/(4t^2)}e^{-t^2R^2}\,dt .
```
To see how the weight works, set ``b=kR/2`` and
``I(b)=\int_0^\infty e^{-s^2-b^2/s^2}\,ds``. For ``b>0``,
differentiate under the integral and substitute ``v=b/s``.
This gives ``I'(b)=-2I(b)``. The Gaussian value at zero,
``I(0)=\sqrt\pi/2``, fixes the normalization.

At fixed ``t`` the spatial factor separates into Cartesian Gaussians.
```math
e^{-t^2R^2}=e^{-t^2(x-x')^2}\,e^{-t^2(y-y')^2}\,e^{-t^2(z-z')^2}.
```
One quadrature over ``t`` combines the three-factor products.
[Galerkin discretization](@ref) shows how the spatial factors act in
a finite basis.

## Use the free-space inverse on a finite source

The source is represented inside a box and extended by zero for the
convolution. The Green's function still has free-space conditions at
infinity and introduces no periodic images. Omitted source tails,
interpolation inside the box and projecting the result back into the
finite basis contribute separate errors. Increasing the box at comparable
resolution helps test the tail and boundary effects.

`apply_poisson` and `apply_helmholtz` use the positive kernels
``4\pi G_k``. The `solve_*` forms divide by ``4\pi``. Both multiply the
source units by length squared. In atomic charge units, `electric_potential`
reports the energy of a positive unit test charge in hartree.

Gaussian separation was used in multiresolution electronic structure and
in the double-bubble-and-cube work behind DAGE. The following chapters
develop HKQM's Galerkin representation of those free-space actions.
[Harrison et al., J. Chem. Phys. 121, 11587–11598 (2004)](https://doi.org/10.1063/1.1791051) ·
[Solala et al., J. Chem. Phys. 146, 084102 (2017)](https://doi.org/10.1063/1.4976557)
