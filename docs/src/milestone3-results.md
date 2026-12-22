# Milestone 3 restricted Hartree–Fock results

## Reproduction

Run from the package checkout after resolving dependencies for the Julia
minor version in use.

```sh
julia +1.10 --project -e 'using Pkg; Pkg.test()'
julia +1.13 --project -e 'using Pkg; Pkg.test()'
julia +1.13 --project -t1 benchmark/milestone3.jl /tmp/milestone3
julia +1.13 --project -t1 benchmark/milestone3.jl /tmp/milestone3-two two exact nested_scf
julia +1.13 --project examples/restricted-hartree-fock.jl
julia +1.13 --project=docs -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.instantiate()'
julia +1.13 --project=docs docs/make.jl
```

The optional benchmark arguments select comma-separated systems
(`two`, `anisotropic`, `double`), mass styles and strategies. Each argument
also accepts `all`. The script saves solver summaries, convergence histories,
inner tolerance comparisons, cross-evaluated energy and an environment
record. The checked measurements are in `benchmark/milestone3-results`.

The baseline was commit `0f341bad2c59be23c6418c5d5c87aa188830c1bc`
on `quantum_system`. Numerical measurements use the Milestone 3 working
tree on Julia 1.13.5, x86-64 Linux, AMD Ryzen 9 9950X, one Julia thread and
one OpenBLAS thread. Direct dependencies and versions are listed in the
checked environment record. These include PolynomialBases 0.4.28,
FastGaussQuadrature 1.3.0, Unitful 1.29.0, KernelAbstractions 0.9.48,
SpecialFunctions 2.9.2 and TensorOperations 5.8.5.

## Test environments

The baseline `Pkg.test()` passed all 366 checks on both Julia 1.10.14
and 1.13.5. Run each minor with its own resolved manifest. The existing
local manifest initially caused an OpenSSL stdlib resolution error under
Julia 1.10.14. Fresh version-specific environments resolved successfully
offline using the installed registry and package cache. The test and
documentation runs used temporary environments with the checkout's
dependency declarations.

Final `Pkg.test()` passed all 463 checks on each version, including 97 RHF
checks. The documentation built and the standalone RHF example converged
on Julia 1.10.14 and 1.13.5. Documenter reported remote-HEAD and deployment
environment warnings during local builds.

## Fixed-grid validation

The independent reference in `test/rhf-reference.jl` constructs explicit
Lagrange polynomials and derivatives, assembles dense metric, kinetic and
potential loads, and applies explicit weak pair products and exchange.
It uses the grid's raw separable Coulomb kernel factors and tail
configuration. A dense generalized eigendecomposition solves the small
reference SCF problem. These comparisons measure operator, energy and SCF
parity within each discrete model. On the 5³-coefficient reference grids
the arbitrary-trial Fock action agreed to 3e-13 in its coefficient
comparison, and both SCF strategies agreed with the two-electron dense
reference to 2e-10 hartree. The Hermiticity, triangular block-action and
same-block trace checks had 1e-12 hartree test thresholds. These are
fixed-grid regression thresholds, independent of continuum Coulomb
accuracy.

The sign and factors of two are checked through the two-electron identity,
the same-block energy trace, the actual discrete energy derivative,
Hermiticity and a complex occupied-unitary rotation. Tests also cover
input nonmutation, rank deficiency, arbitrary trial states, triangular
exchange application counts, failed inner solves, and normalization.
The initialization checks use the noninteracting limit and then restart
from a previous solution with interactions enabled.

## Benchmark settings

The benchmark uses a 12-bohr box with two elements of six Lobatto points
per axis, for 11³ shared coefficients. It uses Float64, the default 124-point
segmented auxiliary rule and the default disabled tail correction. Both
methods use the same physical trial functions for each case. The one-well
seeds have Gaussian exponent coefficients (0.5, 0.75, 0.8), with a second
seed multiplied by x for the anisotropic case. The double-well seeds are
Gaussians of exponent 0.65 centered at the two Gaussian well centers
`(-1.9,0,0)` and `(1.6,0.27,0)`. See `model` in the benchmark for the
external potential coefficients. Exact local integration uses eight
Gauss–Legendre points per axis in each element. Lumped projection uses
the Lobatto nodes. Both keep the same finite-box boundary treatment.

Each run uses a shift of −4 hartree, damping of 0.7, an energy-change
tolerance of 1e-8 hartree, a principal-angle sine tolerance of 1e-6 and a
block residual tolerance of 2e-6 hartree. The standard nested runs use
an inner residual tolerance of 1e-7 hartree. Inner energy and overlap
tests are disabled. The outer and inner budgets are 1000 and 1200 sweeps.
The two-electron exact case also compares a 1e-6 inner tolerance, and
records the separate convenience-initialization cost.

## Solver and mass-style comparison

All twelve matched runs met the energy, subspace and current-Fock residual
criteria, with negative occupied Ritz energies. Within a mass style the
two methods agreed in total energy to within 9e-12 hartree, in electron
density to within 3.2e-7 in the active metric, and had minimum overlap
singular values above 0.999999999997. The maximum final orthogonality error
was about 1e-15, and the maximum electron-count error was below 1e-13.
The sampled history retains every tenth sweep and each terminating point.
Re-running the script saves every sweep.

| Well | Mass | Strategy | Energy (Ha) | Residual (Ha) | Outer / inner sweeps | Hartree / occupied / trial Poisson calls | Helmholtz calls | Warmed (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two | exact | Orbital residual | -3.924330916 | 1.72e-06 | 33 / 0 | 34 / 34 / 0 | 33 | 0.057 |
| Two | exact | Nested | -3.924330916 | 3.82e-07 | 7 / 159 | 8 / 8 / 346 | 166 | 0.251 |
| Two | lumped | Orbital residual | -3.657446269 | 1.98e-06 | 223 / 0 | 224 / 224 / 0 | 223 | 0.148 |
| Two | lumped | Nested | -3.657446269 | 1.31e-07 | 8 / 964 | 9 / 9 / 1960 | 972 | 0.693 |
| Anisotropic | exact | Orbital residual | -13.993966088 | 1.52e-06 | 32 / 0 | 33 / 99 / 0 | 64 | 0.090 |
| Anisotropic | exact | Nested | -13.993966088 | 2.05e-07 | 7 / 132 | 8 / 24 / 1154 | 278 | 0.646 |
| Anisotropic | lumped | Orbital residual | -13.115055680 | 2.00e-06 | 209 / 0 | 210 / 630 / 0 | 418 | 0.278 |
| Anisotropic | lumped | Nested | -13.115055680 | 3.90e-07 | 8 / 933 | 9 / 27 / 7576 | 1882 | 2.117 |
| Double | exact | Orbital residual | -4.196417275 | 1.95e-06 | 85 / 0 | 86 / 258 / 0 | 170 | 0.240 |
| Double | exact | Nested | -4.196417275 | 1.69e-07 | 9 / 463 | 10 / 30 / 3830 | 944 | 2.190 |
| Double | lumped | Orbital residual | -5.118841679 | 2.00e-06 | 235 / 0 | 236 / 708 / 0 | 470 | 0.321 |
| Double | lumped | Nested | -5.118841679 | 1.93e-07 | 10 / 1238 | 11 / 33 / 10044 | 2496 | 2.890 |

The looser inner tolerance used 115 inner sweeps and
258 trial exchange solves, versus 159
and 346 at the tighter tolerance. Both needed
7 outer sweeps. Their final residuals were
1.09e-06 and 3.82e-07 hartree.
An exploratory inner tolerance of 3e-6 stalled at a roughly 2.48e-6
outer residual. The shallower four-electron anisotropic well of depth
6 hartree also failed to bind the second orbital in exploratory runs.
The reported four-electron anisotropic well uses depth 11 hartree.
The convenience two-electron initialization took 50 one-electron
sweeps and 52 Helmholtz applications including
1 final integral diagnostic application.

The direct orbital-residual method is the provisional default. It used
less measured work and less warmed time on these inputs. Exact mass is
the preferred starting representation for this RHF implementation.
Nested SCF remains available as a separate strategy and the grid
constructor continues to accept either mass style.

### Common exact-functional evaluation

The converged lumped coefficients were copied to the exact grid and
reorthonormalized there. Coulomb, exchange and all other energy components
were then recomputed in the exact metric. Values below use the direct
strategy. The CSV also records the nested results.

| Well | Native lumped (Ha) | Transferred exact (Ha) | Native exact (Ha) | Transfer − lumped (Ha) | Transfer − exact (Ha) | Min. overlap | Density difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two | -3.657446 | -3.807369 | -3.924331 | -0.149923 | 0.116962 | 0.992060 | 0.112212 |
| Anisotropic | -13.115056 | -13.494077 | -13.993966 | -0.379022 | 0.499889 | 0.983626 | 0.169203 |
| Double | -5.118842 | -3.714459 | -4.196417 | 1.404383 | 0.481958 | 0.963869 | 0.221922 |

Changing the functional and renormalizing shifted energies in both
directions, depending on the well. The transferred states were higher in
the exact functional by 0.117 to 0.500 hartree. These are fixed-grid
diagnostics and include changes due to normalization. Some mass/style
combinations have appreciable box-edge coefficients, recorded in
`solver.csv`. The measurements characterize these finite-grid stationary solutions.

## Memory and measurement

The warmed wall time and cumulative allocations describe a single
`@timed rhf` invocation following a representative one-sweep warmup on the
same problem. Grid time follows a separate construction warmup. Peak RSS
was 1.43 GB. It is the Julia process high-water mark including compilation, prior cases,
garbage collection and runtime overhead. The CSV separates Hartree,
triangular occupied exchange, arbitrary-trial exchange, and outer and
inner Helmholtz calls. Noninteracting initialization is recorded
separately. Cumulative allocations for the twelve matched runs were 4.5–36.5 MB
for the direct strategy and 22.5–319.4 MB for the nested strategy. Inner Helmholtz counts include trial updates computed by
`eigensolve` while checking termination.

The direct solver holds two occupied blocks during steady-state updates
and eight coefficient-size work fields, including the Hartree field and
contraction buffers, plus element-local workspaces. This excludes caller
seeds, the normalized input block retained by the solver, the grid,
numerical external potential storage and metadata. The nested solver
also uses two inner eigensolver blocks and its scratch. Workspace bytes
in the CSV describe the shared RHF work fields and local workspaces.
A Float64 coefficient array on a hypothetical 512³ grid is 1 GiB.
Ten orbitals therefore require 20 GiB for two blocks and approximately
8 GiB for the eight full-grid fields before the exclusions above.
The analogous nested estimate is 52 GiB with the two extra inner orbital
blocks and four inner scratch fields. ComplexF64 doubles those coefficient
payloads. These are size estimates,
independent of the benchmark's measured RSS.

## Legacy interface

The primary API is in `HKQM.QuantumSystem`. Its determinant density and
Coulomb multiplier on Lobatto grids now use projected products. The
older signed electric-potential adapter keeps its charge convention.
The top-level legacy state and SCF interfaces and the
`QuantumSystem.scf` fixed-point path remain available for previous
workflows. Molecular, magnetic, GPU and distributed HF calculations
were outside this validation.
