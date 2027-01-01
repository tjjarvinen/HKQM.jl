# Milestone 7 results

M7 adds magnetic one-particle and restricted self-consistent solves in the
modern Galerkin framework. The Hamiltonian accepts general vector potentials.
The weak magnetic source uses the active mass metric and the existing
field-free preconditioner. The [magnetic calculations guide](../../docs/src/magnetic-calculations.md)
covers the sign and unit conventions, finite-box status, ForwardDiff workflow,
current analysis and optional visualization.

## Environment and validation

The starting commit on `magnetic_currents` was `af6dbaf`, equal to the
checkout's `master` and `origin/master`. The unmodified default suite passed
1,055 assertions. After M7 the full default CPU test suite passed 1,192
assertions, including 137 new magnetic assertions. Measurements used a Ryzen 9 9950X, Julia 1.13.5,
KernelAbstractions 0.9.48, Libxc.jl 0.3.27, CPU Libxc 7.0.0, two Julia threads
and one OpenBLAS thread. The benchmark was run with `-O1`. Its cold samples
include first-call compilation and its warm samples are individual
elapsed-time measurements. Allocation figures are cumulative bytes reported by
Julia. Grid construction, peak resident memory and device memory are outside
those measurements. The original checkout's bitwise coordinate-equality test
in `test/test-new.jl` also failed in a separate `-O1` run, so regression
validation uses Julia's default optimization level.

The session exposed neither AMD nor NVIDIA device nodes. An AMDGPU load probe
also encountered an `UnsafeAtomics.device` import error in the available
package environment. Native/staged GPU regressions remain pending. The
selectable AMDGPU and CUDA test routes and an opt-in parity harness are
included for finite magnetic actions, current residency, FP32/FP64 and
FP64 restricted response. On a working device the M6 library-selection
options also apply to `benchmark/milestone7.jl`.

## Gaussian-well benchmarks

The one-centre attraction is **−7 exp(−0.25x² − 0.35y² − 0.4z²)** hartree.
The two-centre attraction is a sum of two wells, each of depth 4 hartree
with exponents (0.65, 0.42, 0.55) and centres (±1, 0, 0) bohr.
These models use Gaussian potential wells. Each axis uses
two elements of order 5 in [−4,4] bohr. All FP64 rows in the table used exact
mass, shift −5 hartree, damping 0.7 and a residual tolerance of 10⁻⁸ hartree.
The complex run restarts from the real reference with Bz = 0.1 a.u.

| Method | Real sweeps | Finite-field sweeps | E(0), Eh | E(B), Eh | Warm real / complex, ms | 80-sweep ξzz, a.u. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Schrödinger | 46 | 38 | −3.940195253 | −3.939251285 | 16 / 71 | −0.18883375 |
| HF | 51 | 42 | −6.957827086 | −6.955783176 | 37 / 145 | −0.40888679 |
| LDA | 52 | 43 | −6.939545337 | −6.937485888 | 50 / 144 | −0.41199753 |
| PBE | 53 | 43 | −6.981451509 | −6.979405601 | 67 / 148 | −0.40928861 |
| PBE0 | 52 | 43 | −6.989038864 | −6.986993514 | 73 / 197 | −0.40917615 |
| Two-centre HF | 94 | 71 | −3.468920137 | −3.466066618 | 62 / 241 | −0.57109005 |

The benchmark records the full 5, 10, 20, 40 and 80-sweep histories,
changes in current and orbital tangents between sampled sweeps, continuity,
surface flux and central-difference comparisons at 0.02, 0.01 and 0.004 a.u.
For the one-centre HF case the 40-to-80-sweep current change was
6.6×10⁻⁸ in the native-grid L² norm. For the two-centre well it was
1.1×10⁻⁵. At 80 sweeps the one-centre FP64 HF/LDA/PBE/PBE0 tangent residuals
were about 10⁻¹² hartree per atomic field unit, and the two-centre HF residual
was 1.6×10⁻⁸. The one-centre current errors against the 0.01 a.u. difference
were below 7×10⁻⁷ in this grid norm. The HF and PBE0 energy curvatures at 0.01 a.u. gave ξzz = −0.40888574
and −0.40917509 a.u., each within 1.1×10⁻⁶ of the corresponding magnetic
moment result. The smallest finite-difference step began to expose the
finite residual of the reference solves. Current divergence
remained visibly nonzero on the 9³ mesh. The residual and discretization
errors measure different quantities.

FP32 lumped Schrödinger and HF also converged with the recorded 4×10⁻⁵
residual criterion. Their 80-sweep ξzz values were −0.19207 and −0.40135
a.u., respectively. Agreement of the numerical curvature degraded when the
step was reduced. The raw record shows cancellation and reference-residual
effects in FP32, even with a well-behaved tangent trend. The test matrix
compares current and energy derivatives at a nonzero reference for a
vector potential with nonzero divergence and spatially varying curl.
This exercises both the density contribution and the explicit vector
potential contribution to the diamagnetic derivative.

## Harmonic and gauge models

The harmonic wells use **Σωᵢ²rᵢ²/2 − 5** hartree. For Bz = B the analytical
ground energy is **√((ωx+ωy)²+B²)/2 + ωz/2 − 5**. The isotropic limit has
ξzz = −1/4 at unit frequency. The tests check the diamagnetic current
against the analytic Gaussian, as well as symmetry, pure-gauge phase,
symmetric/displaced/Landau gauges and a gauge with nonzero divergence.
The example uses a larger-magnitude Helmholtz shift and lower damping
than the Gaussian cases to stabilize the update in the confining box.

The anisotropic accuracy runs use frequencies (0.85, 1.22, 1.0), Bz = 0.12
and a gauge-origin offset (0.45, −0.28, 0.2) bohr. Increasing from box
half-width 4 and order 6 to half-width 5 and order 8 reduced the centred
energy error from 2.0×10⁻³ to 1.4×10⁻³ hartree, the gauge energy difference
from 1.4×10⁻⁵ to 3.0×10⁻⁶ hartree, and the gauge-current difference from
9.5×10⁻⁴ to 1.6×10⁻⁴ in the native-grid L² norm. The larger half-width 6,
order 9 run gave a 1.1×10⁻³ hartree centred energy error and a 1.6×10⁻⁴
gauge-current difference. At the same half-width of 5 bohr, increasing the
order from 8 to 10 reduced the centred energy error to 2.4×10⁻⁵ hartree and
the gauge-current difference to 8.0×10⁻⁵. The continuity diagnostic remained
sensitive to both box and mesh and did not decrease monotonically.

## Ring demonstrations

The model wells are centred at angles 2πk/N on a radius of 2.2 bohr
for the six-centre ring. The four-centre ring adds π/4 to the angles and
compresses the y coordinates by a factor of 0.8. Each well has depth
5 hartree and Cartesian exponents (0.65, 0.65, 0.85) bohr⁻².
The six- and four-electron HF references converged in 178 and 126 sweeps
on an exact 11³ grid of half-width 6 bohr. Earlier shallow wells of depth
3.5 hartree reached residual tolerance with positive occupied Ritz
values relative to the zero exterior. The measured examples use the
deeper wells. The square variant converged for the chosen seed, occupying
one orientation of the frontier orbitals. Establishing branch uniqueness
would require additional virtual and alternative occupied-state calculations.

The six-centre model exhibited predominantly diatropic circulation, with
a half-plane flux of −0.390 atomic units of current per field and ξzz = −7.70822
at 120 sweeps. Its tangent residual decreased from 3.9×10⁻³ at 40 sweeps
to 1.2×10⁻⁷ at 240 sweeps. The four-centre rectangle showed a paratropic
inner region and a positive half-plane flux of +0.344 at 120 sweeps.
Its net ξzz was still negative and changed from −1.34 to −1.16 between
120 and 240 sweeps. Its tangent residual at 240 sweeps was 2.0×10⁻³.
The grid-scale divergence of both exported fields was substantial.
For the square variant, the tangent residual increased from 0.289 at
40 sweeps to 0.319 at 240 sweeps, and ξzz changed sign. The square current
response was not numerically resolved in this study.

The in-plane arrows use native nodal coordinates. Colour denotes signed
circulation about +z. The 3D view uses one occupied orbital contribution.
Both exports were independently read and checked for dimensions, point and
component order, finite field values and current-component consistency.
CairoMakie 0.15.13 produced the figures. ParaView GUI inspection is pending
because the application is unavailable here.

The exploratory logarithmic Poisson solver and toroidal–poloidal
decomposition are deferred.

## Reproduction

```sh
JULIA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 julia --project test/runtests.jl
JULIA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 julia -O1 --project benchmark/milestone7.jl
HKQM_MAGNETIC_OUTPUT=magnetic-output julia --project development/examples/magnetic-ring-m7.jl --plot --square --response-sweep
python3 development/examples/validate-current-vtr.py magnetic-output/ring-6.vtr magnetic-output/ring-4.vtr
```

The plotting command uses an environment with CairoMakie installed.
Raw logs and rendered samples are under `benchmark/milestone7-results`.
