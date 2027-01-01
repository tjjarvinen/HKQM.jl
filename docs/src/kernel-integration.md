# Constructing the Gaussian factors

Each axis matrix in [Galerkin discretization](@ref) integrates a Gaussian
against two piecewise polynomials. To compute it, work on one pair of
elements at a time and accumulate the resulting blocks at their global
indices. On the same axis the reverse pair contributes the transposed block.

## Put both elements in one coordinate system

Let ``X,Y`` denote the test and source elements in physical coordinates.
The smallest interval covering both has midpoint ``m`` and half-width
``s``. Use that midpoint and scale to transform the target and source coordinates.
```math
r=m+sx,\qquad r'=m+sy,\qquad dr\,dr'=s^2\,dx\,dy .
```
The intervals become ``x\in[a,b]`` and ``y\in[c,d]`` within
``[-1,1]``. The Gaussian argument is now ``\tau(x-y)`` with
``\tau=ts``. Working in a joint coordinate makes the integral independent
of a common translation of both elements.

On each element, solve the Vandermonde system that maps monomial
coefficients to nodal values on its reference interval. Its inverse maps
cardinal nodal vectors to polynomial coefficients. For an element centered
at ``m_X`` with half-width ``s_X``, substitute its reference coordinate
``(m-m_X+sx)/s_X`` into those polynomials and expand binomially.
Write the resulting coefficients as ``(C_X)_{ip}`` for basis index ``i``
and power ``p``. Use the same construction for ``C_Y``.

With degrees ``P,Q`` for the two elements, all basis integrals now follow
from the same rectangular table of monomial moments.
```math
\begin{aligned}
T_{XY}&=s^2 C_X I C_Y^\mathsf{T},\\
I_{pq}&=\int_c^d dy \int_a^b dx\, x^p y^q e^{-\tau^2(x-y)^2},
\qquad 0\le p\le P,\quad 0\le q\le Q .
\end{aligned}
```
At ``t=0`` the exponential is one. The moment splits into independent
polynomial integrals.
```math
I_{pq}(0)=\frac{b^{p+1}-a^{p+1}}{p+1}
          \frac{d^{q+1}-c^{q+1}}{q+1}.
```
The block is then the outer product of basis integrals over the physical
elements.

## Reduce the double moments to endpoint values

For positive ``\tau``, the integration follows this sequence.

```text
Double moment I[p,q]
    → integrate x at fixed y using Gaussian primitives F[k]
    → integrate y at each inner endpoint a and b
    → evaluate Gaussian and erf primitives at u−d and u−c
```

First define ``F_k'(z)=z^k e^{-\tau^2 z^2}``. Integrating a Gaussian
and its first moment gives the two starting primitives. Integration by
parts then lowers the power by two.
```math
\begin{aligned}
F_0(z)&=\frac{\sqrt\pi}{2\tau}\operatorname{erf}(\tau z),\\
F_1(z)&=-\frac{e^{-\tau^2z^2}}{2\tau^2},\\
F_k(z)&=\frac{(k-1)F_{k-2}(z)-z^{k-1}e^{-\tau^2z^2}}{2\tau^2}
\qquad (k\ge2).
\end{aligned}
```
At fixed ``y``, expand ``x^p=((x-y)+y)^p``. The inner integral is
then a sum of primitive differences at ``b-y`` and ``a-y``.
Multiplying by ``y^q`` and integrating leaves
```math
\begin{aligned}
I_{pq}&=\sum_{k=0}^p{p\choose k}
   [L_{p+q-k,k}(b)-L_{p+q-k,k}(a)],\\
L_{n,k}(u)&=\int_c^d y^n F_k(u-y)\,dy .
\end{aligned}
```
Each ``F_k`` is a polynomial times a Gaussian plus a constant times
an error function. To integrate either part, change variables to
``z=u-y``, reverse the limits and expand ``y^n=(u-z)^n``. For the
Gaussian monomial of power ``j`` this yields
```math
\int_{u-d}^{u-c}(u-z)^n z^j e^{-\tau^2 z^2}\,dz
=\sum_{r=0}^n{n\choose r}u^{n-r}(-1)^r
 \big[F_{j+r}(u-c)-F_{j+r}(u-d)\big].
```
For the error-function part use the same sum with the difference of
``H_r``, the primitive of ``z^r\operatorname{erf}(\tau z)``. Integration
by parts differentiates the error function into a Gaussian.
```math
H_r(z)=\frac{z^{r+1}\operatorname{erf}(\tau z)
                -(2\tau/\sqrt\pi)F_{r+1}(z)}{r+1}.
```
The largest Gaussian primitive required is ``F_{P+Q+1}``. Combining
these one-dimensional endpoint terms recovers the double-moment table,
then the polynomial coefficients and the Jacobian produce the desired
element block.

## [Cutoff and leading tail correction](@id gaussian-tail)

After multiplying the three spatial factors, integrate once over the
shared auxiliary parameter. Small ``t`` represents broad Gaussians and
large ``t`` resolves short distances. Yukawa screening suppresses the
broad part. In practice the quadrature stops at a finite cutoff ``T``.

For large ``t`` and a sufficiently smooth source away from the boundary,
substitute ``\mathbf u=t(\mathbf r'-\mathbf r)``. Expanding the source
locally under the Gaussian gives to leading order
```math
\int e^{-t^2|\mathbf r-\mathbf r'|^2}f(\mathbf r')\,d^3r'
 \simeq t^{-3}f(\mathbf r)\int e^{-|\mathbf u|^2}\,d^3u
 = \pi^{3/2} t^{-3} f(\mathbf r).
```
For ``k/T`` small the screening weight is one at leading order.
Integrating the leading term with the kernel prefactor from ``T``
to infinity gives ``\pi f/T^2``. The corresponding weak correction is
```math
\Delta\ell=\frac{\pi}{T^2}M_{\mathrm{exact}}f .
```
With exact mass this adds ``\pi f/T^2`` to the projected coefficients.
Lumped projection uses its diagonal metric on the same weak correction.
Truncation near box walls, nonsmooth sources, insufficient separation
from spatial scales and large ``k/T`` limit the approximation.

## Numerical construction and accuracy

The recurrence is analytic. At finite precision, small ``\tau`` amplifies
intermediate terms through inverse powers, while saturated error functions
can yield nearly cancelling endpoints. Extreme ratios of pair span to
element width also amplify coefficients. Below the threshold
``2\tau<2^{-\lceil b/2\rceil}`` for baseline precision ``b``, the
implementation uses the zero-parameter block. Otherwise it adds BigFloat
guard bits before rounding the assembled factors to storage precision.
The guard policy addresses cancellation without a uniform relative
error bound for small entries.

In the element-pair implementation, `build_F_primitives` generates
the primitive recurrence, `evaluate_G_all` and `evaluate_E_all` tabulate
the Gaussian and erf pieces, and `evaluate_I_all` combines them.
`kernel_block` transforms to cardinal coefficients and `assemble_kernel`
collects global factors. This reduction and the assembled Galerkin
representation extend the earlier DAGE use of separable kernels.

The default segmented Gauss–Legendre rule has 124 nodes up to
8192 bohr⁻¹. Its bounds in bohr⁻¹ are 0, 0.125, 0.5, 2, 8, 32, 128,
512, 2048 and 8192, with respective segment counts of 20, 18, 18, 16, 12,
10, 10, 10 and 10. Convert unitful auxiliary inputs to inverse native
length. Explicit rules need cutoff metadata for the optional tail.
Spatial projection, auxiliary quadrature, cutoff and rounding can be
tested separately as described in [Numerical settings](@ref).
