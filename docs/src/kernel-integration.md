# Constructing the Gaussian factors

Each global axis factor sums element-pair integrals. Restrict its test basis
to element ``X`` and trial basis to ``Y``, then scatter the block to their
global indices. On one symmetric axis, the transposed block supplies the
reverse pair.

## Polynomial representation on an element pair

For the smallest physical interval containing ``X`` and ``Y``, let ``m``
be its midpoint and ``s`` its half-width. Use the same coordinate
``(x-m)/s`` on both elements. Their transformed bounds are
``[a,b]``, ``[c,d]\subseteq[-1,1]`` and the Gaussian parameter becomes
``\tau=ts``. In what follows ``x,y`` denote these transformed coordinates.

The code first solves the Vandermonde system on each element's reference
nodes in BigFloat. The columns of the inverse contain the cardinal
polynomial coefficients. Binomial substitution of the affine map from the
pair coordinate to each element's reference coordinate gives the rows
of coefficient matrices ``C_X,C_Y``. For example, a test basis function is
``\sum_{p=0}^{P}(C_X)_{ip}x^p``. The block is
```math
 T_{XY}=s^2 C_X I C_Y^\mathsf{T},\qquad
 I_{pq}=\int_c^d dy\int_a^b dx\, x^p y^q e^{-\tau^2(x-y)^2}.
```
The factor ``s^2`` is the double Jacobian. Using a common pair coordinate
keeps the integration independent of absolute translation. Very narrow
elements in a wide pair span still amplify power-basis errors.

## Reducing the double moments

For ``\tau>0`` define the primitives ``F_k'(z)=z^k e^{-\tau^2z^2}``.
Integration by parts gives
```math
 F_0(z)=\frac{\sqrt\pi}{2\tau}\operatorname{erf}(\tau z),\qquad
 F_1(z)=-\frac{e^{-\tau^2z^2}}{2\tau^2},\qquad
 F_k(z)=\frac{(k-1)F_{k-2}(z)-z^{k-1}e^{-\tau^2z^2}}{2\tau^2}.
```
The code stores each primitive as a Gaussian times a polynomial plus an
erf coefficient. Expanding ``x^p=((x-y)+y)^p`` and integrating over ``x``
gives
```math
 I_{pq}=\sum_{k=0}^p {p\choose k}\bigl[L_{p+q-k,k}(b)-L_{p+q-k,k}(a)\bigr],
 \qquad L_{n,k}(u)=\int_c^d y^n F_k(u-y)\,dy.
```
To integrate the two parts of ``F_k``, substitute ``z=u-y``, expand
``(u-z)^n``, and evaluate primitives between ``u-d`` and ``u-c``.
For a monomial Gaussian factor of power ``j``, the result is
```math
 G_{n,j}(u)=\sum_{r=0}^n {n\choose r}u^{n-r}(-1)^r
 \bigl[F_{j+r}(u-c)-F_{j+r}(u-d)\bigr].
```
The erf factor uses the same sum with each difference replaced by
``H_r(u-c)-H_r(u-d)``, where
```math
 H_r(z)=\frac{z^{r+1}\operatorname{erf}(\tau z)
                -(2\tau/\sqrt\pi)F_{r+1}(z)}{r+1},
 \qquad H'_r(z)=z^r\operatorname{erf}(\tau z).
```
Thus all moments use ``F_k`` through ``P+Q+1``. In `newkernels.jl`,
`build_F_primitives` builds the recurrence, `evaluate_G_all` and
`evaluate_E_all` tabulate the two integrals at each outer endpoint,
and `evaluate_I_all` combines the tables. `kernel_block` forms the
coefficient block and `assemble_kernel` accumulates it.

## Numerical evaluation and cutoff

The primitives above are analytic identities. Their floating-point
differences can cancel when erf saturates or when inverse powers of ``\tau``
amplify individually large terms at small ``\tau``. If the maximum
argument ``2\tau`` is below the construction threshold ``2^{-\lceil
b/2\rceil}`` for requested precision ``b``, the code uses the outer product
of basis integrals, which is exact at ``t=0``. Otherwise it budgets extra
BigFloat bits for degree, small ``t`` and the pair span relative to
the element widths. The working precision is rounded into 32-bit groups,
and each group shares shifted coefficients and one scoped MPFR precision
across its worker tasks. The assembled matrix is rounded to the chosen
kernel storage type. This guard-bit policy addresses cancellation without
certifying a uniform relative error in small matrix entries.

The default auxiliary grid in inverse bohr uses bounds
``0, 0.125, 0.5, 2, 8, 32, 128, 512, 2048, 8192``, with respectively
``20,18,18,16,12,10,10,10,10`` Gauss–Legendre nodes per interval.
Small ``t`` samples broad Gaussians for long range, and large ``t`` resolves
short distances. Screening downweights the broad Gaussians. Unitful
bounds and weights are converted to native inverse length. An explicit
rule needs cutoff metadata to apply the optional tail correction.

At large ``t`` a localized smooth source gives
``\int e^{-t^2|\mathbf r-\mathbf r'|^2} f(\mathbf r')\,d^3r'
 \simeq \pi^{3/2} t^{-3} f(\mathbf r)``
by rescaling ``\mathbf r'-\mathbf r`` and expanding ``f`` locally.
If the cutoff ``T`` is also large relative to ``k``, the screening factor
is one to leading order. Integration of ``(2/\sqrt\pi)\pi^{3/2} t^{-3}``
from ``T`` to infinity gives ``\pi/T^2``. The correction to the load is
``(\pi/T^2)M_{\rm exact}f``. With exact mass this adds
``(\pi/T^2)f`` to the nodal result. Lumped projection inverts the lumped
metric on the same exact-mass load. Near source-box boundaries the Gaussian
samples only a truncated neighborhood. Large ``k/T``, inadequate spatial
scales or limited regularity can also weaken the approximation.

## Applying and testing the factors

`geensfunctions-new.jl` builds the factors once for each distinct axis
object, applies the screened weights at runtime, and contracts z, y, then
x using reusable scratch. CPU paths use matrix multiplication. Device
paths use resident arrays, dense device multiplication where supported,
and portable contraction kernels for other types. These are execution
choices for the same weak operator.

The Gaussian separation comes from earlier work such as DAGE.
HKQM's Galerkin path replaces the old element-by-element six-index field
representation with global nodal coefficients, weak loads and metric
projection. The element-pair polynomial reduction and the segmented rule
with a weak tail correction are numerical developments in this path.
Storage reuse, task batching and backend support are implementation choices.

Finite source box, coefficient interpolation, weak projection, auxiliary
quadrature, cutoff, rounding and iterative solver convergence contribute
distinct errors. The [Gaussian exercise](guide.md) has full-space analytic
answers to isolate some of these effects. It cannot certify the accuracy
of a molecular calculation or a current.
