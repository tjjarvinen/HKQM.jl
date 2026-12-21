# HKQM.jl — Milestone 1: complete and validate the new Green's function integration framework

## 1. Objective and scope

Complete the new finite-element Green's function implementation in HKQM.jl so that it provides numerically reliable, configurable, reusable Poisson and modified Helmholtz operators. Establish **measured accuracy as a function of the spatial basis, auxiliary quadrature, mass-matrix treatment and numerical types** before proceeding to electronic structure.

This is the first milestone in the overhaul of HKQM.jl. Work in the existing development branch `quantum_system` (singular). The baseline examined during planning was commit `1394c91e2759541a5c449e09ae799f8310883e88` (3 May 2026); inspect the actual checkout and incorporate any more recent changes rather than reverting them. Repository: https://github.com/tjjarvinen/HKQM.jl.

HKQM.jl is intended to solve general numerical quantum mechanics problems with arbitrary potential energy operators, as well as molecular HF, DFT and magnetic response. Do not design the kernel API solely around molecular systems. Future magnetic calculations require complex wavefunctions and forward-mode automatic differentiation.

### Agreed development sequence

1. **This milestone:** complete and validate the new Green's function integrals, configurable grids, both mass-matrix implementations, generic numerical types and public accuracy tests.
2. General bound-state Schrödinger solver for arbitrary potentials that vanish asymptotically (including finite, cutoff harmonic wells), validate end-to-end single-particle calculations, port useful old tests and retire the legacy code. Merge to `master` after that milestone if validation is satisfactory.
3. Restricted HF for simple molecules.
4. Multiorbital HF and numerical validation.
5. GPU/performance work; magnetic-field and AD response calculations; DFT, in later milestones.

The legacy six-dimensional tensor implementation is deliberately retained in this milestone as an independent regression/comparison path. Do not remove it or merge to `master`. Do not reimplement or tune SCF, nuclear pseudopotentials, bubbles–cubes, fast multipoles, DFT or magnetic-current observables here. CPU support is sufficient. Do not unnecessarily constrain future GPU implementations.

## 2. Existing implementation: start here

Inspect the existing project structure and tests before editing. The relevant paths at the planning baseline are:

| Path (relative to repository root) | Responsibility |
|---|---|
| `src/submodules/HelmholtzKernel/HelmholtzKernel.jl` | New kernel module; kernel tensor types and exports |
| `src/submodules/HelmholtzKernel/newkernels.jl` | Analytic primitive functions, polynomial coefficients, block and global kernel construction |
| `src/submodules/HelmholtzKernel/geensfunctions-new.jl` | New kernel tensor construction, `apply_poisson!`, `apply_helmholtz!` (filename spelling at baseline) |
| `src/submodules/HelmholtzKernel/elements.jl` | Legendre/Lobatto element grids and `ElementGridArray`; assembled quadrature weights and precomputed tensors |
| `src/submodules/HelmholtzKernel/integrations.jl` | General integration, derivatives and earlier transformation implementation |
| `src/submodules/HelmholtzKernel/greensfunctions.jl`, `utils.jl` | Earlier transformation abstractions and utilities |
| `src/submodules/QuantumSystem/utils.jl` | High-level Helmholtz wrapper, state solvers and nuclear potential |
| `src/submodules/QuantumSystem/electronic_structure.jl` | High-level electric potential and HF operators |
| `src/submodules/QuantumSystem/test-accuracy.jl` | Existing exploratory accuracy checks |
| `test/test-new.jl`, `test/test-quantumsystem.jl`, `test/runtests.jl` | Current new-framework regression tests |
| `src/tensors.jl`, `src/integrations.jl`, `src/accuracytests.jl`, old tests | Legacy implementations; use for comparison, do not retire now |

Important baseline observations:

- `evaluate_K_block` and `evaluate_K_matrix` already implement the analytic polynomial integrals with BigFloat intermediate coefficients.
- `build_kernel_tensor_1d` constructs a tensor of size (destination points, source points, t points) and currently defaults to Float64.
- `ElementGridArray` constructs one kernel tensor per Cartesian axis and currently hardcodes a composite Legendre t-grid, 32 points per interval for [0,20], [20,100], [100,800] in stripped grid coordinates.
- The new integration routines operate on three-dimensional arrays, unlike the old six-dimensional element/grid-point ordering.
- The raw kernels return a Galerkin load vector. High-level wrappers currently convert this to nodal values using division by `ega.weights`.
- Current raw kernel methods require matching numerical types for kernel, source and destination and use concrete CPU Array signatures; the generic-type work below must remove inappropriate restrictions.
- The exploratory accuracy test should be converted into a supported public interface rather than simply adding another ad hoc printed test.

Run the existing test suite before changes, record Julia version, dependency/environment information and pre-existing failures. The previous branch's CI status was failing; do not assume all failures are caused by this milestone. Fix relevant new-framework defects and report any remaining pre-existing issues without masking them.

## 3. Mathematical conventions and invariants

In atomic units for an isolated system, define positive-kernel integral transformations

$$
(Pf)(\mathbf r)=\int_{\mathbb R^3}\frac{f(\mathbf r')}{|\mathbf r-\mathbf r'|}\,d\mathbf r',
\qquad
(H_k f)(\mathbf r)=\int_{\mathbb R^3}\frac{e^{-k|\mathbf r-\mathbf r'|}}{|\mathbf r-\mathbf r'|} f(\mathbf r')\,d\mathbf r',\quad k>0.
$$

These satisfy $-\nabla^2 Pf=4\pi f$ and $(-\nabla^2+k^2)H_k f=4\pi f$ on full space for suitable decaying sources. $H_0=P$ as a limit. The high-level wrappers may have physical signs, constants and units associated with charge or the Schrödinger equation; audit them explicitly. Do not silently change the positive-kernel mathematical normalization, introduce a sign, divide by $4\pi$ twice, or infer success from normalization of a wavefunction.

The kernels can be separated through

$$
\frac{e^{-kr}}{r}=\frac{2}{\sqrt{\pi}}\int_0^\infty
\exp[-k^2/(4t^2)]\exp[-t^2r^2]dt.
$$

At $k=0$ the additional weight is one. Compute a separable Galerkin kernel block

$$
K_{ij}(t)=\int_{a}^{b}\!dx\int_c^d\!dy\;L_i^{(x)}(x)e^{-t^2(x-y)^2}L_j^{(y)}(y).
$$

For a fixed grid, the Cartesian tensor product of the three matrices acts on the source values. Sum over t with the appropriate weights and prefactor. The result is a **Galerkin load**, not nodal values. A projection back to nodal coefficients is required exactly once, after the complete integration (Section 5).

Preserve existing raw load semantics or provide clearly distinguished raw-load and nodal APIs. If changing a public method's behavior is unavoidable, document the migration and adjust all callers consistently. Never project twice. Maintain the native-coordinate and Unitful conventions at the high-level boundary and document the adopted source/output units. A physically identical setup in bohr and Å should give consistent physical results when the quadrature and source units are transformed consistently.

## 4. Complete and validate analytic one-dimensional kernels

Start with `newkernels.jl`; reuse its F/H/E/G/I primitive recursion and existing basis polynomial machinery. Fix problems revealed by test results, rather than rewriting the derivation without evidence.

### 4.1 Independent kernel tests

Compare selected analytic blocks against **independent high-precision numerical integration** of the original polynomial–Gaussian integrand. Do not use the same primitive recursion to generate the reference. For reference integration, stable local-coordinate evaluation of the Lagrange basis and adaptive/nested quadrature or an independently converged high-order method is appropriate. Resolve the narrow Gaussian ridge near x=y for large t; verify convergence of the reference itself. Keep routine CI cases small.

Cover:

- Legendre and Lobatto bases, low and high polynomial orders.
- Same/overlapping, touching and separated element pairs; unequal element widths and nonsymmetric locations.
- Small, intermediate and large positive t. Test the t→0 limit independently: $K_{ij}(0)=(\int L_i)(\int L_j)$. Handle t=0 explicitly if the API allows it; otherwise validate the limiting behavior and document the domain.
- Translated elements, including substantially displaced coordinates relative to their widths, to reveal cancellation in global polynomial coefficients.
- Symmetry for a same-grid kernel and transpose consistency for reversed source/destination grids, within justified numerical tolerance. Check finite values, not just symmetry.
- Assembly across shared Lobatto endpoints: contributions from both adjacent elements must be included exactly once per local contribution.
- Nonuniform elements and independently chosen x/y/z grids.

Report absolute and norm-relative block errors versus the reference. For high-order/large-t cases where direct reference quadrature is expensive, select representative blocks and use converged high-precision comparisons, symmetry/limits, and whole-equation tests. Report any reference limitations rather than claiming unnecessary digits.

### 4.2 Precision and stability

Expose a configurable construction precision (bits, with a sensible existing-compatible default such as 256). Keep high-precision intermediates until final conversion to the requested storage type. Evaluate whether the existing global polynomial representation causes loss of precision at high order or for translated/narrow elements. Improve coordinate shifting or the arithmetic where needed, while preserving the analytic method. Test roughly 128, 256 and 512 bits for representative difficult cases; not every combination must be run.

Audit BigFloat precision handling with threads. In particular, do not independently change shared/default precision from overlapping worker tasks; ensure intermediate operations use the intended precision, and ensure the previous precision is restored when appropriate. Use safe scoped construction or a synchronized/serial reference path as needed. Verify serial versus threaded construction for reproducibility at the same precision and type, and include repeated builds. Do not claim a type conversion increases the accuracy of coefficients already constructed at insufficient precision.

Avoid unnecessary repeated work, especially recomputation of basis coefficients for each element pair and t where they are invariant. Reuse kernels for identical axes when practical and safe; this is a modest construction-time improvement, not a full optimization milestone. Measure before/after if changes materially affect runtime.

## 5. Support both mass-matrix projection implementations

For source nodal coefficients $f_j$, the integrated load is $b_i=\sum_j K_{ij} f_j$. For the output representation $g(x)=\sum_j g_j L_j(x)$, $b_i=\int L_i g=\sum_j M_{ij}g_j$ with

$$
M_{ij}=\int L_i(x)L_j(x)\,dx,\qquad g=M^{-1}b.
$$

With N Lagrange nodes, the product has degree at most $2N-2$. Gauss–Legendre quadrature is exact to $2N-1$, giving an exact diagonal mass matrix with quadrature weights. Gauss–Lobatto quadrature is exact to $2N-3$, so the diagonal approximation used by the current code is mass lumping rather than the exact polynomial mass matrix.

### Requirements

Implement a user-selectable option for both variants:

- `:lumped`: existing weight-based projection; exact for Legendre and mass-lumped for Lobatto.
- `:exact`: exact polynomial mass matrix. Use the same cheap diagonal path for Legendre; for Lobatto calculate the local exact mass matrices and assemble globally including shared endpoints.

Names such as `mass_matrix=:lumped` / `:exact` on a grid or a projection configuration are suggested. Choose an idiomatic, type-stable API consistent with the new architecture. Retain the current lumped behavior as the initial default for backward compatibility; decide if that should change **after** the accuracy and cost comparison. Both options must remain available. Do not silently force Lobatto to use just one option.

Construct each one-dimensional global mass matrix once, using exact polynomial integration or a quadrature rule of sufficient order independent of the Lobatto nodal quadrature. Include the physical element scale and assemble shared nodes correctly. Factorize the SPD one-dimensional matrices once (or use an equivalent stable solve) and reuse them. Exploit the three Cartesian directions:

$$
M=M_x\otimes M_y\otimes M_z,\qquad
g=(M_x^{-1}\otimes M_y^{-1}\otimes M_z^{-1})b.
$$

Apply three one-dimensional linear solves or mathematically equivalent structured contractions to the reshaped load. Do not construct or invert a dense three-dimensional mass matrix. The lumped path should continue to use elementwise division by the product weights. Use the raw load **after** t-integration and apply the chosen mass projection once. Do not recompute a factorization for every t or k.

Both projection choices must accept the promoted calculation type described in Section 7, including complex and Dual inputs. Select suitable generic fallbacks/solves if a fast same-type solver does not accept a mixed-type RHS. Do not drop derivatives or imaginary parts, or require permanent complex copies of real kernel matrices.

### Tests and comparison

- Legendre exact mass matrices agree with quadrature weights on diagonal and vanish off diagonal, including nonuniform elements.
- For a two-node Lobatto element on [0,1], the exact matrix is [2 1; 1 2]/6 and the lumped matrix is diag(1/2,1/2). Extend tests to higher order and assembled shared nodes.
- Exact matrices are symmetric positive definite at tested resolutions. Check assembly against independent local contributions and verify recovery of known polynomial nodal coefficients from M*g.
- Verify projection of identified loads for real, complex and Dual numerical types.
- Compare Legendre, Lobatto-lumped and Lobatto-exact on the same analytical Poisson/Helmholtz exercises. Within the Lobatto comparison, reuse exactly the same raw kernel tensors and t grid so that only projection changes.
- Report accuracy and time for projection alone, and for full equation application.

Do not globally change unrelated `integrate`, `braket` or kinetic operators in this milestone simply because the exact mass matrix is available. The mass-matrix option concerns the Galerkin-to-nodal projection. For accuracy-study metrics, state explicitly whether an integral uses quadrature weights or exact polynomial overlaps. The algebraic load contraction $f^\dagger b$ should agree with $f^\dagger M g$ when the corresponding exact projection is used (consistent native units). Distinguish such representation-consistency checks from physical errors against analytic full-space solutions. Reconsider scalar products for the eigensolver in milestone 2 if necessary.

## 6. Configurable auxiliary t-integration

Remove the assumption that one hardcoded t grid is optimal for every spatial grid.

- Provide a public way to specify an existing t grid or a configuration containing intervals/bounds, quadrature nodes per interval and a cutoff. Retain an equivalent to the existing composite Legendre grid as a documented starting/default setting if appropriate.
- Permit independent spatial grids in x/y/z but enforce compatible t nodes and weights across the three axes of a single operator; reject incompatible grids rather than silently using x weights for inconsistent y/z kernels.
- Validate positive finite widths, quadrature points and cutoff/domain. Support $k>0$ and the $k=0$ limit in the lower-level kernel where mathematically defined, including consistent treatment of t=0 if exposed.
- Treat t as inverse length in the native coordinate convention; t nodes, weights, k and cutoff must scale together when the physical coordinates are expressed in different units. Explicitly document expectations at stripped and Unitful APIs.
- Keep precomputed kernels independent of k. Helmholtz uses the same spatial Gaussian tensors as Poisson, with an additional weight depending on k.
- Compare larger cutoffs, more t nodes and interval distributions. Ensure small t and the large-t/near-local regime are adequately resolved. Investigate truncation and quadrature errors separately.
- A tail correction is not mandatory a priori. Investigate whether sufficiently accurate results are achieved by well-resolved extended t quadrature. If cutoff extension is excessively costly or the target cannot be reached efficiently, implement a justified correction with an on/off option and compare it to a converged extended-grid result for both Poisson and Helmholtz. Record if the existing legacy correction is not applicable unchanged to the new Galerkin load. Never use a correction just to force agreement with one benchmark.

Do not attempt automatic global optimization of t-grid parameters at this stage. The accuracy studies should inform reasonable defaults and future parameter selection.

## 7. First-class generic numerical type support

This is an architectural requirement, not just a Float32 optimization.

### 7.1 Independent numerical types

Separate:

1. Kernel construction arithmetic (BigFloat with adjustable precision).
2. Stored real kernel coefficient type (e.g. Float32 or Float64, configurable).
3. Input source/wavefunction type (real, complex, dual or compatible types).
4. Helmholtz k and other calculation scalar types.
5. Result/workspace type promoted from the types actually involved in each operation.

Allow explicit selection of kernel storage type without first degrading the construction precision. For instance, build a high-precision kernel directly into Float32 storage or Float64 storage. Avoid needless intermediate Float64 conversion, including in t nodes/weights, spatial grids, constants and type conversion utilities. FP64 is the primary accuracy-study path. FP32 should be genuinely FP32 when grid, kernels, source and k use FP32, not secretly calculate in FP64 and downcast.

Support real-valued kernel tensors acting on complex and/or Dual-valued inputs without storing the kernels in a complex or Dual format. Use promoted work/output arrays and the appropriate contraction/linear-solve methods; avoid implicit demotion and concrete same-type signatures such as `Array{T,3}` for every argument. For an in-place API, validate that the destination can represent the result; allocating APIs should infer the correct output type. Avoid hardcoding FP64 constants that force unwanted promotion. Preserve Unitful conversions outside the performance-sensitive raw operations.

Use Julia generic numerical interfaces; do not restrict general code to a union of Float32 and Float64. Future Float128, other extended-precision real types and BigFloat use should not be prevented by artificial restrictions. No mandatory external FP128 dependency or FP128 performance/accuracy study in this milestone. A small BigFloat/generic fallback smoke test is valuable if practical. Backend optimization and GPU support are deferred, but keep the interface and data layout adaptable.

### 7.2 Mandatory type tests

Exercise both equations and both mass-matrix treatments on small grids, with representative combinations rather than a full Cartesian product:

- Float64 kernels and real Float64 input.
- Float32 kernels and real Float32 input; confirm result and workspace types and measure accuracy versus FP64.
- ComplexF64 and ComplexF32 source functions using corresponding real kernels and real k.
- Mixed Float32/Float64 where sensible, confirming correct promotion.
- Real kernels with `ForwardDiff.Dual` source or Helmholtz k.
- Complex-valued differentiated quantity with real Dual components, using a real scalar objective or real/imaginary components as appropriate (e.g. magnetic-response-style Complex{Dual} data). Confirm no loss of derivatives in both projection modes.

For complex input, compare $P(a+ib)=Pa+iPb$ and the corresponding Helmholtz identity for independent real inputs. Use independent known real references where possible. Norm-based metrics should use absolute value/magnitude and conjugation where appropriate.

### 7.3 Forward-mode AD validation

The scope is the numerical integration/application and mass projection, not full SCF differentiation, coordinate differentiation, differentiation through kernel construction, or reverse mode.

Test differentiation through the source parameter, e.g. $\rho(\lambda)=\rho_0+\lambda\rho_1$, for which $\partial_\lambda P\rho=P\rho_1$ and likewise for Helmholtz at fixed k. Also test a nontrivial smooth scalar objective, to exercise integration/output conversions.

Test differentiation through positive k using the exact differentiated t-weight

$$
\frac{d}{dk}e^{-k^2/(4t^2)}
=-\frac{k}{2t^2}e^{-k^2/(4t^2)}.
$$

Compare the AD derivative against an independent contraction with this differentiated weight (and a finite difference with step-size/convergence sanity checks where useful). Test the high-level Helmholtz wrapper's parameter/unit conversion so k is not cast to a plain scalar. A test of only changing the source with k held fixed is not sufficient. Record appropriate derivative tolerances; do not demand FP64-like absolute precision from FP32.

## 8. Public accuracy-testing API

Accuracy tests are a supported **user-facing feature**, not only CI assertions or benchmarking scripts. Users should be able to supply a grid/configuration they intend to use in real calculations and evaluate its accuracy for physically relevant source sizes and k values.

Refactor/reuse `QuantumSystem/test-accuracy.jl` and any other useful existing checks. Provide documented, exported/documented public functions, for example:

```julia
p = poisson_accuracy(grid; alpha=1.0, center=(0, 0, 0))
h = helmholtz_accuracy(grid; alpha=1.0, k=2.0)
```

These names/signatures are proposals; keep them consistent with existing submodule exports and Unitful conventions. Reuse the supplied grid, kernels, t-grid/mass settings and numerical types; do not silently rebuild a different grid, substitute more accurate t parameters, or promote the measured path to a different precision. Provide control over test-function width, centre, Helmholtz k, source/function number type and useful cases. The parameter units must be explicit or inferred unambiguously from grid units and documented, with a Unitful example.

Return structured numerical results (an idiomatic NamedTuple or type) instead of only printing or returning pass/fail. Include:

- Maximum absolute error and, when meaningful, its location.
- Quadrature-weighted RMS error (state the normalization).
- Relative L2 error (weighted; avoid division by zero for zero reference norm).
- Integrated-quantity error and reference value where applicable.
- Numerical and reference norms/values sufficient to interpret the errors.
- Solver/application runtime if measured, with its timing convention.
- Relevant grid sizes/types, basis, mass projection, t settings, source parameters, k, units and calculation precision.

Do not require every result to contain complete 3D arrays; make computed/reference arrays optional if useful. Provide a compact summary/display, but allow programmatic consumption without printing. Document what absolute quantities and units a 1e-6 threshold refers to. Avoid relative pointwise division near zeros; use scale-aware norm diagnostics. Tests and accuracy study scripts should use these same public functions.

### 8.1 Poisson analytical references

Use at least a normalized Gaussian source:

$$
\rho(\mathbf r)=(\alpha/\pi)^{3/2}e^{-\alpha|\mathbf r-\mathbf c|^2},\qquad
P\rho(\mathbf r)=\frac{\operatorname{erf}(\sqrt{\alpha}|\mathbf r-\mathbf c|)}{|\mathbf r-\mathbf c|}.
$$

At the centre the analytic potential is $2\sqrt{\alpha/\pi}$. The full-space Coulomb integral $\int\rho P\rho\,d\mathbf r=\sqrt{2\alpha/\pi}$; the conventional single-distribution electrostatic self-energy includes a factor of 1/2 if reported under that name. Clearly distinguish the full integral from the energy with this factor, and charge sign from number-density convention. Test the high-level physical wrapper separately as appropriate.

Include different widths and displacements (including near an element interface and a grid node), and if useful Gaussian pair Coulomb integrals for independently positioned sources. Test pointwise potentials and integrated quantities. The May 2026 exploratory result was approximately -0.84443527 versus -0.84444465 (error 9.38e-6 for that sign convention/setup); reproduce the setup if available as a historical comparison, not as the new accuracy ceiling.

### 8.2 Helmholtz analytical references

Construct a manufactured localized solution:

$$
u(\mathbf r)=e^{-\alpha|\mathbf r-\mathbf c|^2},\qquad
f_k(\mathbf r)=\frac{6\alpha-4\alpha^2|\mathbf r-\mathbf c|^2+k^2}{4\pi}u(\mathbf r).
$$

Then the full-space positive Yukawa kernel applied to $f_k$ gives $u$. This tests the Green's function directly, without depending on the Schrödinger Hamiltonian, normalization or SCF. Extend to multiple widths, displaced centres, small/moderate/large k relative to the spatial scales, and nonsymmetric grids. Optionally add an independently evaluated Yukawa/Gaussian test as a cross-check. The manufactured Poisson case with k=0 is useful in addition to the nonzero-net-charge Gaussian Poisson test.

Check the Poisson limit at the raw level as k approaches zero (k=0 if supported). Compare high-level unit conversions and prefactors independently; do not compare only wavefunctions normalized after the update.

### 8.3 Interpretation and accuracy targets

Full-space references differ from a finite simulation box because the original continuous source is truncated/interpolated on the finite box. The finite-box, spatial interpolation, t quadrature/truncation, mass projection and kernel arithmetic errors all contribute. This is intentional for the public grid-diagnostic functions. In studies, vary one factor while controlling the others; supplement with independent 1D block tests or finite-domain/reference quadrature to isolate algorithm errors.

For representative smooth, suitably resolved **FP64** benchmarks in documented atomic/native units and with order-one reference scales, the intended maximum absolute error is 1e-6, preferably 1e-7 to 1e-8; similarly aim for 1e-6 or better for relative-L2 and integrated errors on these representative cases. Use explicitly documented units and scales for quantities of different dimensions/magnitudes. A deliberately coarse grid, tiny box or insufficient t cutoff may fail accuracy targets and should demonstrate convergence, not be required to give high accuracy. Use FP32-appropriate thresholds and report observed loss relative to FP64. No artificial tolerances designed to hide errors.

A public diagnostic API should truthfully report actual errors even when exceeding a target; CI should assert justified thresholds on fixed, documented test cases. The numerical goal is reproducible and controllable high accuracy, not tuning one special example.

## 9. Systematic accuracy studies and benchmarks

Provide reproducible Julia scripts in an appropriate existing benchmark/accuracy-study location. Separate modest CI regressions from longer offline studies. Reuse the public diagnostic functions and save summary output in a machine-readable format (CSV or equivalent) plus an understandable Markdown report. Do not commit large generated kernel tensors, trajectories, or huge log files.

Proposed coverage (adjust costs intelligently and justify changes; do **not** run a full Cartesian product):

| Factor | Initial study |
|---|---|
| Number of polynomial nodes per element | 8, 12, 16, 24, 32; clarify that N nodes represent degree N-1 |
| Element widths, count and distribution | Several spatial resolutions, include nonuniform/adapted and anisotropic cases |
| Box size | Several sizes at comparable spatial resolution; expose finite-domain error |
| Basis and projection | Legendre diagonal, Lobatto lumped, Lobatto exact |
| Gaussian source | Several characteristic widths and placements, including off-centre |
| k | Small/medium/large values on the chosen length scale |
| t quadrature | Vary cutoff, nodes and interval placement independently; compare correction if implemented |
| Construction precision | 128, 256, 512 bits on representative/difficult cases |
| Kernel storage and runtime type | FP64 as primary, FP32 comparison |
| Threading | Serial and selected multi-thread configurations |

First establish an economical reference setup with converged t quadrature, adequate box and sufficient precision. Vary one factor at a time to establish error sources, then investigate representative challenging combinations and order 32. Report the actual values for all settings; recommend practical grids for smooth sources of the tested widths, not a universal grid for all potentials.

For each relevant case record kernel construction time (including mass assembly/factorization where applicable), projection time, cached operator application time, memory required for stored kernels and workspaces, numerical error metrics and hardware/software/Julia thread configuration. Record compilation/warm-up separately; repeat warmed timings and report a robust statistic plus sample count. Use reasonable scope; avoid extensive unrelated performance tuning.

Where feasible, compare old vs new Poisson and Helmholtz integrations on genuinely equivalent physical grids, source arrays, t nodes/weights and output conventions. Account for the layout permutation from the legacy six-dimensional tensor order to flattened spatial axes and for raw-load versus nodal normalization. If the legacy path has no exact counterpart for some nonuniform/Lobatto cases, state which subset is comparable. Compare against **independent analytical references** as the ground truth. Improved accuracy relative to the old implementation is desirable and disagreement is not a failure if the new result is demonstrably more accurate.

The primary deliverables of the study are:
- Demonstrated accuracy/convergence for each equation, with representative FP64 cases meeting the target.
- Evidence about whether exact Lobatto projection matters at relevant orders and spacings, including cost.
- Evidence about stability and practicality at approximately 32 nodes per element.
- Recommendations for t integration and construction precision, with justification.
- Initial FP32 accuracy/cost and generic-number correctness results.
- Known failure regimes and limits; no claims of broad molecular accuracy before the next milestones.

## 10. Tests, documentation, and implementation quality

Add focused tests to the standard new-framework test runner. If helpful, use a separate test file for kernels, mass matrix, type/AD and public diagnostics. Run package tests with Julia's project test command; exercise supported stable Julia versions/CI where possible and report the commands and actual outcomes. Keep normal tests fast enough for CI; no expensive order-32 whole-grid sweeps in default tests unless demonstrated reasonable. Retain the old reference path and document how to run legacy comparisons or tests separately. Do not change unrelated dependency bounds just to make the milestone pass; if a specific compatibility fix is needed, explain it.

Document:
- Mathematical convention and native/physical unit handling.
- Distinction between raw Galerkin load and nodal output; both projection options and their defaults.
- Configurable t-grid and construction precision / kernel-storage type.
- Promoted real/complex/Dual source and k API, including example of Float32 and an AD example.
- Public accuracy functions and interpretation of result fields.
- How to run the convergence/benchmark scripts and findings, including quantitative limitations.
- Clear project status: validated Green's function infrastructure, not yet validated general molecular HF. Do not conflate single-electron or HF convergence with this milestone.

Maintain code style and public naming conventions; prioritize reusable implementation over duplicated special cases. Use sensible type-stable dispatch and keep raw numerical work independent of physical high-level operators as far as practical. Do not introduce a GPU-only dependency or require external FP128 packages. Unitful, existing Julia dependencies and ForwardDiff may be reused. Any unavoidable design deviations should be described in the milestone report.

## 11. Suggested execution order

1. Inspect checkout, read existing repository instructions, establish baseline tests and reference cases.
2. Verify and complete one-dimensional analytic kernel construction, precision/threading and assembly. Add independent block tests first.
3. Separate explicit t-grid configuration, precomputation and raw application; establish correct units, normalization and high-level integration wrappers.
4. Implement exact and lumped mass projection; validate on small matrices and assembled grids.
5. Complete generic numerical type handling and AD support across kernel application, projection and high-level wrappers.
6. Implement public accuracy diagnostics with analytic references and focused regression tests.
7. Run staged accuracy studies, legacy comparisons and performance measurements. Investigate and address limiting errors (including t-tail and cancellation) as the data require. Re-run affected regressions.
8. Update documentation, record results and confirm the test suite. Leave the branch ready for review, not merged.

The sequence is flexible where it helps isolate errors. Work incrementally; verify a small correctness test before extending to expensive parameter sweeps.

## 12. Acceptance checklist and handover

A completed milestone should deliver:

- [ ] New analytic Gaussian kernel construction is independently validated on representative element blocks and assembled grids.
- [ ] Legendre/Lobatto bases, nonuniform elements, nonsymmetric boxes and independent x/y/z axes work.
- [ ] Construction precision and real stored kernel type can be selected independently; serial/threaded reproducibility is tested.
- [ ] Auxiliary t-grid and cutoff are configurable, with clear physical scaling and consistent across-axis weights.
- [ ] Both exact and lumped mass-matrix projections work with correct endpoint assembly and no double projection; both retained.
- [ ] Poisson and modified Helmholtz raw and high-level paths have correct normalization, Galerkin/nodal handling and units.
- [ ] FP64 and actual FP32 runtime calculations work; ComplexF64, ComplexF32, Dual and relevant mixed types pass tests; no intentional barrier to future extended precision.
- [ ] ForwardDiff correctness tested through source and Helmholtz k, including relevant complex-valued response data.
- [ ] User-callable analytical Poisson and Helmholtz accuracy functions return structured results for supplied grids and test-function parameters.
- [ ] FP64 representative smooth, sufficiently resolved cases meet the agreed 1e-6 accuracy criterion with explicit metrics/units; 1e-7 to 1e-8 preferred and measured where achievable.
- [ ] Convergence studies separate spatial, box, t, precision and mass-projection effects; approximately 32 nodes per element assessed.
- [ ] Legacy/new comparison and accuracy-grounded interpretation are completed; legacy path remains present and usable.
- [ ] Setup, application, projection and memory benchmark results are reproducible; documented parameter recommendations and known limitations are provided.
- [ ] CI/package test results and baseline issues reported, relevant failures resolved, and documentation updated.
- [ ] No merging to master, deletion of legacy path, or unrelated SCF/DFT/magnetic solver redesign in this milestone.

At handover provide a short developer summary listing the files changed, public API and examples, tests/commands and pass/fail status, tables of measured accuracy and performance (including settings), unresolved issues and any deliberate decisions that differ from this specification. Include a recommendation on the mass-matrix default and t-grid parameters **based on the measurements**, but retain both projection variants. If some target is not achieved, show actual results and explain the limiting issue; do not declare the milestone complete without evidence.

The next milestone should use these results to finish a generic bound-state Schrödinger solver, including finite/cutoff harmonic wells with a zero exterior potential, before retiring the legacy path and merging the overhaul.
