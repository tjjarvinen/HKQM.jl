# HKQM.jl — Milestone 3: restricted Hartree–Fock on numerical grids

## 1. Objective, scope and starting point

Finish a **working, validated CPU restricted Hartree–Fock (RHF) implementation for electrons in a generic external potential** on the numerical Lobatto spectral-element representation established in Milestones 1 and 2. Build on existing code rather than implementing a separate electronic structure framework. The milestone is intended to establish a working foundation suitable for review and subsequent merge of `quantum_system` into `master`.

Repository: https://github.com/tjjarvinen/HKQM.jl. Work on the existing development branch `quantum_system` (singular). Inspect the actual checkout, repository instructions, current changes, dependencies and CI. Incorporate more recent development rather than resetting the branch. Milestone 2 is represented by commit `0f341bad2c59be23c6418c5d5c87aa188830c1bc` (Schrödinger equation solver, 22 December 2026); use it as a reference, not a required checkout.

Read the current versions of:

- `docs/src/milestone1-results.md`, `docs/src/milestone2-results.md`, `docs/src/bound-states.md`, `docs/src/galerkin-kernels.md` and the accuracy documentation.
- `src/submodules/QuantumSystem/electronic_structure.jl`, `quantum_states.jl`, `operators.jl`, `galerkin-operators.jl`, `solvers.jl` and the submodule entry point.
- `src/submodules/HelmholtzKernel/`, including grid, metric, kernel and workspace APIs.
- The original `src/scf.jl` and relevant legacy state/operator implementations and tests, where useful for comparison and migration.
- Existing tests and benchmark scripts, especially Milestone 1 and Milestone 2 results and tests.

Run the existing test suite before making changes where possible; record the checkout commit, Julia/dependency versions, test outcomes and pre-existing failures. Preserve successful Milestone 1/2 functionality and results. Do not mask failures or introduce unrelated dependency changes.

### 1.1 Agreed work

1. Reuse and modernize the existing RHF components in `QuantumSystem` (including `SlaterDeterminant`, density/electric potential, Coulomb, exchange, projected Fock matrix and HF energy).
2. Make density products, Coulomb and exchange operations consistent with the previously chosen grid metric and exact/lumped projection. Retain both mass-matrix styles and compare them quantitatively.
3. Implement a general matrix-free, fixed-occupied-subspace Fock operator applicable to arbitrary compatible trial states and usable by the Milestone 2 residual eigensolver.
4. Provide two working RHF solver strategies:
   - **Direct nonlinear orbital-residual SCF**: one preconditioned update of the entire occupied block per Fock construction, following the original HKQM per-orbital approach but using the new residual-preconditioned formulation.
   - **Nested SCF**: solve the fixed Fock eigenproblem using the Milestone 2 eigensolver before updating the occupied block.
5. Provide user-supplied initial states and a convenient noninteracting starting-state option for the model systems. Provide a structured result, basic convergence controls, energy decomposition and verbosity.
6. Validate against independent fixed-grid references and identities; compare achievable accuracy, exact/lumped discretizations, convergence behaviour and cost of both strategies. Provide callable accuracy tests, reproducible benchmarks and a results report.
7. Complete documentation, regression testing and migration review. Leave the branch ready for review and a later merge to `master`; do not perform the merge automatically.

### 1.2 Explicitly outside the milestone

No virtual orbitals or excited-state HF calculations; no UHF/ROHF, fractional occupations, spin polarization or DFT; no molecular/atomic input implementation or nuclear potentials; no nuclear repulsion term; no magnetic response or automatic differentiation through an entire converged HF calculation; no general initial-state or symmetry-selection research, explicit symmetry projection, or exploration of symmetry-broken solutions; no DIIS, adaptive damping/mixing, level shifting or advanced SCF acceleration; no GPU implementation/optimization, GPU/main-RAM offloading, `Mmap` orbital storage, distributed performance engineering, new auxiliary-grid strategies or kernel tuning; no systematic spatial-basis/order/element-size convergence study; no bubbles–cubes or fast multipoles. Preserve the architecture for these future extensions.

The noninteracting initial-state option is a practical convenience, not a solution to the general initial-state problem of the Green's function methodology. The latter is a major future research topic. Likewise, this work is not intended to settle the convergence properties of HF on realistic molecules or the final choice of default SCF strategy.

## 2. Mathematical conventions and discretization

Use atomic units for the formulas below and retain the established Unitful/high-level sign and length-scale adapters. The external potential is an arbitrary static real Hermitian local potential (callable or numerical field); it is not required to have an atomic origin. Use the existing Lobatto kinetic and local-potential operators. The solver targets localized, bound occupied orbitals on the finite source box, as in Milestone 2. Keep the existing outer-boundary treatment; do not silently change the physical model to a hard-wall problem or claim arbitrary excited/continuum solutions. The Legendre Green's-function integration path remains available, but a Legendre electronic eigensolver is out of scope.

For the positive Coulomb kernel, define

$$
(C f)(\mathbf r)=\int\frac{f(\mathbf r')}{|\mathbf r-\mathbf r'|}\,d\mathbf r',\qquad
-\nabla^2 C=4\pi I.
$$

Use the existing positive Galerkin load and mass projection (`apply_poisson` or corresponding validated workspace API). Do not apply a second projection or an additional factor of $4\pi$. The high-level conversion from a signed charge density to potential must not inadvertently introduce an electron charge sign when constructing the repulsive electron–electron Coulomb energy.

Let $M_s$ be the active three-dimensional tensor-product mass metric: exact $M$ or lumped diagonal $W$. Write $C_s=M_s^{-1}G$ for the discretized Coulomb action on coefficients, where $G$ is the raw symmetric Galerkin load, including the existing configured tail correction if selected. Brackets must use the matching metric:

$$
\langle f,g\rangle_s=f^\dagger M_s g.
$$

Do not form a dense 3D metric, Green's matrix, Fock matrix or density matrix in production. Preserve the existing tensor-separable operators, independently selectable quadrature and storage/calculation precision, kernel defaults (including the current 124-point default and existing tail policy), and native-coordinate/unit conventions. Use the same auxiliary rule and tail policy when comparing two mass styles or solvers.

### 2.1 Density products and projected multiplication

This is a central correctness requirement, not merely a performance optimization. The existing `ketbra`/`density_operator` uses nodal pointwise multiplication with correct complex conjugation. `ScalarOperator` application likewise uses pointwise multiplication. Those semantics are useful for lumped collocation and for representing raw sampled fields, but simply combining them with an exact mass bracket can produce a non-Hermitian or energetically inconsistent discrete Fock operator.

Define a consistent bilinear product of coefficient fields

$$
B_s(u,v)=\mathcal P_s[uv],
$$

where $\mathcal P_s$ is exact Galerkin projection (implemented using element-local extended quadrature) or the matching lumped nodal collocation procedure. For exact projection, produce the local weak load by integrating the represented functions and basis functions, assemble shared endpoints once, and solve/project in the active mass metric. For lumped projection, use the existing fast pointwise nodal path. Treat multiplication by a fixed represented numerical field as a linear operator on the trial coefficients. Ensure that for complex fields its metric adjoint is multiplication by the conjugate field (with the same projection/quadrature).

Reuse/extend the Milestone 2 `LocalPotential` implementation and reusable local workspaces rather than implementing another interpolation and projection engine. For products of represented polynomial fields, choose suitable element quadrature to evaluate the triple-polynomial weak integrals accurately (e.g. Gauss–Legendre $q$ with $2q-1\ge3p$ for equal degree $p$, or equivalent suitable per-element degree-aware rule). This is separate from the auxiliary Coulomb integration. Preserve explicit quadrature configuration and callable-versus-represented-field distinctions. Avoid building a global overintegration grid or extended full-domain fields. Do not change legacy pointwise field APIs silently: add or document the appropriate projected-density/product operation explicitly, and migrate the HF path to it.

Ensure the same multiplication/projector convention is used for density formation, exchange application, Coulomb potential application and electronic energy evaluation. In particular, do not substitute a different collocation interpolation for the adjoint product in the exchange action. Use one consistent symmetric discrete trilinear form for all factors. Avoid artificial positivity clipping of projected densities or other nonlinear manipulations that would break energy/operator consistency; characterize artifacts of representation if encountered.

### 2.2 Restricted closed-shell Fock operator

Use $N$ orthonormal spatial orbitals $\psi_i$, each doubly occupied, giving $2N$ electrons. Use a single documented occupancy convention consistently; the following uses orbital density (half the electron density) to match the older implementation:

$$
q_{ij}=B_s(\psi_i^*,\psi_j),\qquad d=\sum_{i=1}^{N}q_{ii},\qquad \rho=2d.
$$

The one-electron Hamiltonian is

$$
h=T+V_{\rm ext},\qquad T=-\tfrac12\nabla^2.
$$

For the represented orbital density, construct $j=C_s[d]$ once per fixed occupied-block construction. Then define, on an arbitrary trial orbital $\phi$,

$$
J\phi=B_s(j,\phi),\qquad
K\phi=\sum_{i=1}^{N}B_s\left(\psi_i,C_s[B_s(\psi_i^*,\phi)]\right),
$$

$$
F[\Psi]\phi=h\phi+2J\phi-K\phi.
$$

If the code uses total electron density instead, the corresponding Hartree potential $C_s[\rho]$ is used with no additional factor of two. State clearly which convention all public functions/results use. Retain conjugation for complex orbitals, including off-diagonal pair densities. For a fixed $\psi_i$, let $D_i\phi=B_s(\psi_i^*,\phi)$. With compatible projected multiplication, its active-metric adjoint is $D_i^\sharp g=B_s(\psi_i,g)$, so the exchange operator is $\sum_i D_i^\sharp C_s D_i$. This is a useful implementation/verification identity ensuring metric Hermiticity. Use the physical adjoint, not the Euclidean transpose of an exact-mass coefficient operator.

### 2.3 Energy functional and consistency

Evaluate the individual energies from the same orbitals and discrete operators:

$$
E_T=2\sum_i\langle\psi_i,T\psi_i\rangle_s,\quad
E_{\rm ext}=2\sum_i\langle\psi_i,V_{\rm ext}\psi_i\rangle_s,
$$

$$
E_H=2\langle d,C_s d\rangle_s,\qquad
E_X=-\sum_{ij}\langle q_{ij},C_s q_{ij}\rangle_s,
$$

$$
E_{\rm HF}=E_T+E_{\rm ext}+E_H+E_X.
$$

Use real parts for physically real scalar energies only after checking that spurious imaginary components are numerical noise (do not use `real` to hide errors in operators). There is no nuclear repulsion or other classical-source energy in this milestone. Return kinetic, external potential, Hartree, exchange, total electronic energy and occupied orbital energies.

The existing `hf_energy` trace expression is reusable: for an orthonormal block with the Fock operator constructed from that same block,

$$
E_{\rm HF}=\sum_i\langle\psi_i,h\psi_i\rangle_s+
\operatorname{Tr}(\Lambda),\qquad
\Lambda_{ij}=\langle\psi_i,F[\Psi]\psi_j\rangle_s.
$$

This identity does not require $\Lambda$ to be diagonal; its trace is invariant to occupied-orbital rotation. At self-consistency after canonicalization, it becomes $\sum_i(h_{ii}+\varepsilon_i)$. Check both expressions against the decomposed energy. Do not use a matrix from an earlier SCF iteration to compute this check. On small independent test cases check the actual discrete energy derivative as well (e.g. a centered finite difference along an orthonormalized tangent perturbation $\delta\Psi$, against $4\operatorname{Re}\sum_i\langle\delta\psi_i,F[\Psi]\psi_i\rangle_s$). This verifies more than just agreement between two expressions that share a mistake.

## 3. Reuse of existing code and public operator interface

The existing `QuantumSystem/electronic_structure.jl` is the primary starting point. Retain `SlaterDeterminant`, `density_operator`, `charge_density`, `electric_potential`, `coulomb_operator`, `exchange_operator`, `fock_matrix`, `overlap_matrix` and `hf_energy` ideas/working functionality, adapting them to the new representation as required. The old top-level implementation is useful for understanding the original single-update algorithm, but it does not define the new numerical conventions.

- Make the determinant representation suitably parametric/type-stable if practical without unnecessary API breakage. Preserve compatible per-orbital storage, existing unit conventions and active-metric orthonormalization; check shared compatible grid, shape, types and units; reject rank-deficient or invalid inputs explicitly. Do not silently force real FP64 everywhere.
- Preserve the existing orthogonalization routines from Milestone 2 instead of duplicating them. Validate the normalization and orthonormality of supplied orbitals.
- Generalize `exchange_operator(sd, i)` into a callable/applicable **fixed occupied-block** nonlocal operator that acts on arbitrary compatible trial orbital(s); retain useful index-based compatibility where appropriate. Similarly expose the Fock operator. Construction must bind the occupied block and Hartree potential consistently. Do not accidentally mutate the block that defines the operator during a nested solve.
- Use the existing `AbstractOperator`/Hamiltonian interface and `eigensolve` (inspect the actual extension points, including its generic operator fallback). Efficient in-place/workspace actions are strongly preferred for repeated applications. It is not necessary to rewrite the eigensolver. Any specialized Fock fast path should yield the same action as the ordinary operator, including units, active metric and adjoints where supported.
- A small occupied-subspace matrix from `fock_matrix` is still useful for residuals, canonicalization and diagnostics, and is not the full spatial Fock matrix. Avoid dense spatial matrix formation in solver code. Inspect the old `pmap` usage; favor simple deterministic CPU loops and safe shared workspace reuse initially. Do not remove still useful legacy distributed/GPU/magnetic capabilities solely to modernize RHF.
- Correct or deprecate misleading mutating interfaces (`scf!` in the old implementation only rebinds its local determinant in some paths); specify which input/output arrays may be mutated. Prefer non-mutating public solver semantics like `eigensolve`, with explicit mutating operations where useful.

Public names should follow repository conventions. Suggested API shape (illustrative, not required literal signature):

```julia
F = fock_operator(h, occupied)
Fψ = F * ψ
result = rhf(h, occupied; strategy=:orbital_residual, ...)
result = rhf(h, n_electrons; grid=grid,
             initial=:noninteracting, strategy=:nested_scf, ...)
```

Document that RHF requires an even positive electron count and fixed doubly occupied orbitals; reject unsupported occupation requests clearly. An internal noninteracting/interaction-scale-zero reference/testing option is useful, but special spin/occupation extensions are not required now. Both solver strategies must share the very same Fock/energy machinery and be selectable explicitly. Do not commit to a long-term default before assessing the measured benchmarks; document and recommend a provisional default based on the results, for user review.

## 4. SCF solver strategies

### 4.1 Primary comparison: direct nonlinear orbital-residual SCF

The original HKQM RHF approach performs one orbital update for every occupied state before constructing a new Fock operator. It was designed to avoid constructing the full numerical Fock matrix and solving a complete intermediate eigenproblem that will change on the next SCF iteration. Preserve this idea with the new residual-preconditioned methodology; distinguish it from the obsolete **direct integral fixed-point iteration** from before Milestone 2. Suggested strategy name `:orbital_residual`.

For an orthonormal block $\Psi$ in the active metric, use the projected Fock matrix and rotation-covariant occupied-subspace residual:

$$
\Lambda=\Psi^\dagger M_s F[\Psi]\Psi,\qquad R=F[\Psi]\Psi-\Psi\Lambda.
$$

Use the existing fixed-negative-shift Helmholtz preconditioner (same mathematical convention and units as Milestone 2). For $T=-a\nabla^2$ and $\mu<0$, the free-space resolvent is represented by

$$
G_\mu\approx(T-\mu I)^{-1}=\frac{H_k}{4\pi a},\qquad k=\sqrt{-\mu/a}.
$$

Here $H_k$ denotes the existing positive Yukawa kernel integral action, not the one-electron Hamiltonian. For electrons in a.u., $a=1/2$. Apply precisely the same load/projection/normalization as the Milestone 2 preconditioner, not a newly invented sign or normalization.

One nonlinear sweep:

1. Use the current orthonormal occupied block as a read-only snapshot. Form density and Hartree potential and apply $F[\Psi]$ to those orbitals.
2. Form the residual against the occupied subspace (no full spatial Fock matrix). Avoid unnecessary storage or repeated computation of Fock images; computing/applying the small $N\times N$ projected matrix is fine.
3. Take a damped preconditioned step, $\psi_i^{\rm trial}=\psi_i-\eta G_\mu R_i$, using a common fixed negative shift and configurable positive damping as the initial baseline. If using an additional occupied-space projection of the search direction before retraction, document the choice and test the residual sign and update consistency. Reuse existing primitives rather than duplicating them.
4. Orthonormalize the trial block in the same mass metric and replace the old block only after the sweep is complete. Do not turn this into an order-dependent in-place Gauss–Seidel update by accidentally using a mixture of old and new orbitals to form pair densities.
5. Build the new Fock information for the new block to evaluate convergence; reuse it for the next sweep when practical. Repeat until SCF criteria hold or iteration limit/failure.

A single sweep is one nonlinear iteration, not one full converged eigensolve. At an invariant subspace the block residual vanishes even if the occupied orbitals are not canonical. Do not force unnecessary diagonalization each sweep. Final canonicalization is sufficient for the baseline, using the small projected Fock matrix (as in Milestone 2); report energies/residuals of the returned canonical states. No explicit symmetry-sector management. Do not assume a monotonically decreasing energy for arbitrary damping, nor claim global HF minimization from convergence alone. Document the fixed shift, damping and limitations. Positive intermediate Ritz/orbital energies must not by themselves prohibit a fixed-negative-shift update. Do not shift the physical external potential to fix them.

### 4.2 Reference/alternative: nested SCF

Suggested strategy name `:nested_scf`. Initialize an orthonormal occupied block. In each outer iteration:

1. Freeze the occupied block and its Coulomb and exchange contributions.
2. Solve the fixed Hermitian Fock eigenproblem for $N$ accessible occupied candidates, using the validated Milestone 2 block `eigensolve` with residual update. Reuse previous orbitals as seeds. Pass the correct kinetic operator/mass conventions when using a custom Fock operator. Initial implementation may use the generic operator path, with reusable fast actions where appropriate.
3. Orthonormalize/canonicalize according to the existing eigensolver semantics, verify the inner solver status, and construct the next Fock operator from the returned occupied orbitals.
4. Check outer convergence using the updated Fock operator and block. Do not report SCF convergence based solely on a successful inner solve. On inner nonconvergence, report the condition clearly; do not silently treat an unconverged fixed Fock solve as finished (allow a documented inexact-inner continuation if useful for experiments, provided all final outer criteria are checked).

Expose independent inner solver controls (e.g. inner maxiter, energy/overlap/residual tolerances, fixed shift, damping, rotation strategy using existing Milestone 2 options). Do not require the fixed Fock eigenproblem to be solved more accurately than useful at every outer iteration; compare a representative tight and looser inner tolerance on at least one well-behaved case, with identical final SCF criteria. No advanced convergence acceleration or automatic adaptive schedules required. Use a non-mixing baseline, document any optional simple damping of consistent orbital updates, and never mix only the Hartree density while leaving exchange inconsistent.

### 4.3 Initial occupied states

Support user-supplied states (including restart from a previous compatible HF solution), and an explicit convenience option which obtains $N$ noninteracting eigenstates of the one-electron Hamiltonian using the Milestone 2 eigensolver. Accept user-supplied seeds for that noninteracting solve as appropriate. For the convenience option provide a small documented deterministic construction of linearly independent localized smooth trial functions for the supported model wells, e.g. a Gaussian envelope and diverse low-order polynomial or displaced Gaussian factors, using the physical grid/box and reasonable configurable scales. The default must not just repeat one radial Gaussian for every orbital, nor silently inject random symmetry breaking. Use a simple practical choice, not a general-purpose initial-state search, atomic orbital generator or symmetry optimizer.

Make clear that the noninteracting option itself needs adequate initial trial states, that input subspace can restrict which solutions are found, and that no global-lowest guarantee is made. Report failure/nonconvergence if the convenience guess cannot produce the requested valid bound block; allow users to supply their own states. Positive-energy intermediate trials are acceptable. Choose test potentials deep enough to hold the interacting occupied states relative to their exterior potential; avoid claiming an unbound occupied solution is a physical success. Record whether the noninteracting initialization was used and its cost separately from the HF iterations. No virtual-state computation or special symmetry tests are required.

## 5. Convergence, result and verbosity

Use the same final **physical discrete** convergence checks for both strategies, evaluated with the Fock operator constructed from the *current* occupied block, not the old frozen Fock matrix. At minimum:

- Absolute change of total HF electronic energy (hartree), independently configurable tolerance.
- Change of occupied subspace, invariant under phase and unitary rotations. Use the singular values of $S_{ij}=\langle\psi_i^{\rm old},\psi_j^{\rm new}\rangle_s$ (e.g. $1-\sigma_{\min}$ or the existing Milestone 2 convention; document definition). Density change in the active metric can be reported as an additional diagnostic; do not make a phase-sensitive elementwise orbital difference the primary criterion.
- Self-consistent occupied-space Fock residual $R=F[\Psi]\Psi-\Psi\Lambda$; use a documented block norm such as $\sqrt{\sum_i\langle R_i,R_i\rangle_s}$ in hartree after unit conversion, with optional per-state values/relative scaling. At final canonicalization, also check canonical residuals $F\psi_i-\varepsilon_i\psi_i$.
- Orthonormality error $\|\Psi^\dagger M_s\Psi-I\|$ and total electron count from density integration. Monitor as numerical invariants.

Expose configurable max iterations and criteria with meaningful defaults compatible with Milestone 2 (e.g. absolute energy-change tolerance around $10^{-8}$ hartree, subspace and primary residual tolerance around $10^{-6}$ with documented normalization; adjust defaults based on stable test measurements). These are solver convergence controls, **not promised physical HF energy accuracy**. Permit reasonable user overrides, independently of inner-solver tolerance. Do not declare convergence if enabled criteria are stale or absent; keep valid first-iteration semantics. Report nonfinite values, invalid inputs, loss of rank or kernel/solver errors clearly. On ordinary maxiter exhaustion or nonconvergence return the last valid approximation with `converged=false`, status and diagnostics; invalid arguments may throw. If no valid approximation exists, report the failure explicitly.

Return a structured result akin to `EigensolveResult`, including occupied states/determinant, canonical occupied Ritz energies, decomposed total energy, convergence flag, termination reason/status, number of outer sweeps, inner iterations/status where relevant, and useful structured history. Track electron count, residuals, energy components, subspace/density change, orthogonality, and actual application counts/timing. Do not store a long history of all orbital arrays, pair-density fields or Fock images. Optional diagnostics may have a documented cadence, but final checks must be up to date. Final canonicalization should not change the occupied subspace, density or total energy beyond roundoff; validate this and reevaluate reported quantities if necessary. Return diagnostics even in silent mode.

Provide a verbosity control consistent with Milestone 2 (`verbosity=0` silent, `1` concise per-outer-iteration energy/change/residual and final status, `2` detailed inner iterations, per-orbital information, subspace/orthogonality, timings and application counts where available). Pass appropriate verbosity/IO to inner eigensolver without double printing. Do not compute expensive extra diagnostics just because of printing unless explicitly requested. Test silent and verbose modes. Explicitly document time spent on noninteracting initialization, Fock construction, inner solver and optional diagnostic evaluation.

## 6. Memory, performance and numerical types

This work establishes the basic method, not the fastest possible HF calculation. Preserve the architectural advantages of the original method and do not implement unnecessary storage or full-basis dense operations. Let $M_g$ be the number of grid coefficients and $N$ the number of occupied spatial orbitals. Occupied orbital data should scale as $O(M_gN)$, not as $O(M_g^2)$ or $O(M_gN^2)$ retained pair fields. Avoid constructing a full 3D Fock/Hamiltonian/mass/Green matrix or a 3D density matrix. Only small occupied-block matrices ($N\times N$) for projections, overlaps and rotations are needed; orthogonalization and rotation have real data movement and work costs and are not free. Explicit dense spatial operators are permitted only in small, independent validation/reference calculations.

- Compute the Hartree potential once per fixed occupied block per Fock construction. Reuse it for that frozen operator. Reuse density/product/Poisson/Helmholtz and local-potential workspaces sequentially where possible. Retain the old/new occupied-block semantics; if the next block can first store Fock actions and then residuals/updates, reuse it safely. Document any third block or additional full-grid copies required. Avoid silently allocating per-pair or per-orbital full-grid workspaces. Use a small bounded number of full-grid buffers and element-local scratch, respecting the existing batching/workspace budgets.
- When applying exchange to the **same frozen occupied block** that defines the Fock operator, use the pair symmetry $q_{ji}=q_{ij}^*$ and $C_s[q_{ji}]=C_s[q_{ij}]^*$. Compute the Poisson potential for each unique pair $i\le j$ once and accumulate both exchange action contributions when $i\ne j$; for a single diagonal pair accumulate just once. This can reduce the pair Poisson count of a full occupied-block exchange action from $N^2$ to $N(N+1)/2$, separate from the Hartree calculation. Account for any additional energy/diagnostic calls. No persistent all-pair density/potential cache is required, and no global quadruple integral tensor. Test the optimized block action against the straightforward sum for real and complex states. If an arbitrary trial block differs from the frozen occupied block (as in most inner nested iterations), the same triangular pair shortcut does not apply; implement the correct general exchange action. Use common logic where possible and keep the count difference visible in benchmarks.
- An $N\times N$ matrix of scalar projected Fock entries and small-matrix diagonalization are allowed. The direct nonlinear method should not perform an unnecessary dense full-basis diagonalization or complete nested fixed-Fock eigensolve. It still has exchange, orthogonalization and projection costs. Be precise about the distinction between avoiding a full spatial Fock matrix and being cost-free/linear in electron count: straightforward exchange uses quadratic numbers of orbital pair Poisson applications per full occupied sweep. Modern iterative HF methods can likewise be matrix-free; the research interest here is the original HKQM nonlinear residual update together with separated Green's-function contractions and future accelerator suitability. Do not claim a general superiority before measurement.
- Retain generic array and number type interfaces where practical; do not make `Array{Float64}` or `Vector{QuantumState}` with avoidable abstract typing a new architectural requirement. Preserve real kernel storage with complex coefficient fields and correct scalar promotion, units and conjugation. Validate real and complex FP64 full HF paths and FP32 where practical (use precision-appropriate tolerances and report limitations); preserve the existing Milestone 1/2 generic operation-level/AD support. Do not impose a new arbitrary-precision or Dual-number small-matrix eigensolver requirement: the existing `eigensolve` limits its real small-matrix precision to Float32/Float64. Full SCF differentiation, magnetic response, GPU and FP128 support are later work. No new dependency purely for generic eigendecomposition is required.
- Measure actual allocations and workspace sizes and provide a clear theoretical memory model. In FP64 one $512^3$ coefficient array is 1 GiB (ComplexF64 is 2 GiB); ten occupied states require 10 GiB per real block, or 20 GiB for two blocks, BEFORE caller-retained initial states, shared buffers, weights, kernels, metadata and local scratch. Provide an analogous large-grid estimate if useful using actual workspace accounting, but do not require allocating such large grids. Distinguish cumulative allocations, retained numerical payload and peak process RSS (runtime, compilation and GC may influence it). Future optimization may keep inactive wavefunctions in main RAM or use mmap; do not implement offloading or mmap now, but avoid coupling the public data model unnecessarily to one resident accelerator device.

## 7. Validation programme

The goal is to **measure achievable accuracy and convergence on fixed, representative grids**, not to demand an arbitrary physical energy error. Preserve fully meaningful arithmetic/operator consistency tests with justified tolerances. Choose achievable moderate CI cases and separate longer characterization runs. Do not start a systematic spatial-order or domain-size convergence survey or a study of physical/Cartesian symmetry effects.

### 7.1 Focused operator and energy checks

Use independent references where possible. Include both active mass styles and independently chosen real/complex states (not only real input cast to complex):

1. Density/pair products: conjugation, symmetry, charge normalization, compatible-grid and shape checks, exact projected products against an independently integrated small Galerkin load, and pointwise/lumped identity. Validate that $\int\rho\,d\mathbf r=2N$ for normalized occupied states with the consistent quadrature/metric. Check current representation and native-coordinate volume conventions; compare equivalent physical bohr and Å cases as applicable. Preserve signed charge/electric potential conventions outside HF.
2. Coulomb/Poisson: correct positive repulsion and normalization, active-metric Hermiticity, known simple source tests using established Milestone 1/2 accuracy APIs. Preserve auxiliary rule and tail semantics. No new kernel development required.
3. Exchange: Hermiticity in the active metric, correct conjugation of complex pair densities, expected positive exchange operator $K$ within numerical tolerance for the positive Coulomb kernel, and the negative exchange sign in $F$. Verify general trial action against independent small references and direct per-orbital summation. Verify pair-symmetric block action against unsymmetrized reference and actual call counts. Test one-orbital self-Coulomb/exchange cancellation $J_1\psi_1=K_1\psi_1$; this is an **operator identity**, not a demand to support odd-electron RHF. For the two-electron RHF occupied orbital the net electron–electron term is $J_1\psi_1$, not zero; $E_H=2J_{11}$, $E_X=-J_{11}$, net interaction energy $J_{11}$.
4. Fock action: verify fixed-occupied-state linearity for trial orbitals, correctness of $h+2J-K$ components, real/complex active-metric Hermiticity, consistent adjoints where supported, and relation between operator action and independently assembled projected Fock matrix. Measure raw Hermiticity error before wrapping a small matrix in `Hermitian` for canonicalization; do not hide errors by blindly symmetrizing the operator.
5. Energy: equality of decomposed and trace formulas for the *same* orthonormal block even before convergence; check invariance of density, Fock action, exchange and total energy under nontrivial occupied-unitary rotations (including complex rotations); check directional derivative consistency as in section 2.3. Confirm noninteracting limit gives twice the sum of occupied one-electron energies and correct one-particle wavefunctions, using established Milestone 2 tests.
6. State/solver contracts: normalization, orthonormality, status and history, input nonmutation/mutation as documented, invalid electron count/shape/grid/type, rank deficiency, maxiter exhaustion, noninteracting initialization option and user-supplied restart. Include a positive intermediate-energy starting state for a system with a bound solution if practical. Test verbosity 0 (including nested solver output). Verify both methods evaluate final residual against the Fock operator of the returned state, not the prior iteration's Fock.

Independent discrete ground/subspace tests are important: construct a small generalized HF reference without a production dense operator. For example, on a sufficiently small Lobatto grid, independently assemble the active mass and kinetic and potential loads using element integration and explicit matrices; construct the discretized Coulomb action independently from separable raw kernel factors or small reference quadrature, project pair products using explicit integration, and form trial/reference Fock matrix columns or a sufficiently small dense reference problem. Use a conventional small-matrix SCF with independent eigendecomposition and explicit energy calculation. Avoid a giant four-index tensor even in validation when smaller references suffice. Where a reference uses the same discrete kernel data, state exactly what is independent and what is shared; it tests operator/product/SCF parity, not continuum Coulomb accuracy. Compare within each active metric separately. If a truly independent continuum RHF solution is economical for a simple well, optionally report it with its own convergence/reference error; it is not required for this milestone. Do not describe agreement with a discrete reference as a proof of continuum accuracy or convergence to the global minimum. Compare runs in the same accessible minimum when possible and explain distinct self-consistent solutions without launching a separate symmetry study.

### 7.2 Representative validation systems

Choose finite attractive smooth external potentials, with a negligible bound-state amplitude at the box boundary where practical. The potential should tend to zero in the exterior (or have a clearly documented physical reference); make wells deep enough to bind all requested interacting electrons. Reuse Milestone 2 potential/benchmark infrastructure where practical and modify parameters if necessary. Do not use singular nuclear potentials or atomic-system-specific data. Start with:

| Case | Purpose |
| --- | --- |
| Noninteracting limit, one or multiple doubly occupied spatial states | Reproduce Milestone 2 fixed-grid solutions (with the factor of two in electronic energy). |
| Two-electron smooth localized well | Simplest physical RHF problem, verifies Coulomb and exchange identities and self-consistency. A suitably deepened smooth manufactured/cutoff well or Gaussian well is acceptable. |
| Four-electron smooth anisotropic single well | Genuine exchange between distinct occupied orbitals; avoid an exactly/near-degenerate partially occupied multiplet in the main validation case. |
| Four-electron smooth asymmetric double well | Nonspherical, multi-orbital HF and convergence comparison; adapt earlier asymmetric Gaussian double-well parameters to bind the interacting electrons. |

Use deterministic accessible initial states; test at least the convenience noninteracting initialization and explicit seeds on representative cases. The anisotropic and asymmetric tests are not a study of symmetry restrictions. Do not add a demanding spherical partially occupied degenerate multiplet or require that a Cartesian-discretized continuous system reproduce all rotational symmetries; explicit investigation of symmetry and starting-subspace selection is postponed.

### 7.3 Exact versus lumped mass matrices (central scientific comparison)

The earlier original implementations used the lumped-style collocation treatment rather than the new exact mass formulation. This comparison should be emphasized for a potential future methodological article.

Run the two SCF strategies under both mass styles for the representative two-electron and multi-orbital cases (all four combinations when feasible; give concrete reasons if any combination fails). Use identical physical external potential and electron count, physical box, element partition, nodal order, coordinate convention, default auxiliary quadrature and tail setting. Keep potential/product quadrature controls comparable and document the distinct prescribed numerical multiplication/projection schemes: exact overintegrates projected products, lumped uses its nodal rule; that difference is intrinsic to the studied formulations. Do not confound the comparison by changing spatial resolution or changing the Poisson rule as a new optimization. Choose the same physical trial functions for comparisons, re-normalized and orthonormalized independently in each active metric. If noninteracting seeds are generated for each metric, note that the intermediate seed solutions differ and use matched raw trial functions; additionally use a common physically matched seed where useful. Use the same final outer convergence criteria in comparable units; record residual norms per metric and any tolerances/initialization differences, not just iteration counts.

Report separately for each mass style and solver:

- Total HF energy and kinetic/external/Hartree/exchange components, canonical occupied energies, and errors relative to independent discrete reference for that style where available.
- Density and occupied-subspace differences (not elementwise orbital differences sensitive to phase or rotations), charge normalization, final residual, final orthogonality and measured box-edge amplitude where useful.
- Convergence history, iterations, actual Poisson/Helmholtz applications (separate initialization, Fock action, diagnostics) and warmed runtime/memory.

**Common energy evaluation:** To help separate differences in the discrete energy evaluation from differences in the electronic states, take the converged lumped orbitals on the same physical nodal grid, copy/transfer their represented coefficients to an equivalent exact-metric grid and reorthonormalize there using the exact bracket. Evaluate the full exact-discretized HF energy from those transferred orbitals (recompute density/Hartree/exchange, not just a changed final bracket) and compare with the exact-optimized state:

- $E_L[\Psi_L]$: native lumped solution evaluated with its lumped functional.
- $E_E[\widetilde\Psi_L]$: transferred/reorthonormalized lumped solution evaluated with the exact functional.
- $E_E[\Psi_E]$: exact-optimized solution evaluated with its matching exact functional.

Report $E_E[\widetilde\Psi_L]-E_L[\Psi_L]$ (change from functional/metric and required normalization) and $E_E[\widetilde\Psi_L]-E_E[\Psi_E]$ (state/subspace effect at fixed exact functional). The metric transfer must not mutate the source states or silently mix incompatible grids; compare overlap/principal angles and density with a common, defined metric. These are diagnostic separations, not a rigorous decomposition of continuum error; normalization changes contribute, and different stationary solutions may complicate interpretation. Do not assert exact mass implies exact continuum energy, or guaranteed ordering of energies between two different discretizations. If the exact solution is not the global minimum, a cross-evaluation energy difference need not have the sign associated with a minimum. Quantify and discuss observed differences; no required universal energy improvement or continuum target.

### 7.4 SCF strategy comparison

Use common inputs, physical/discrete settings, damping/shift controls where comparable, and identical outer convergence criteria for both methods. On a given mass style use the same starting occupied block, so pure solver differences are not confounded by seeding. Both methods must be usable without DIIS on representative stable cases. Nonconverged or oscillatory cases should be reported honestly rather than selecting only favourable results. If a case needs different legitimate damping to converge, report matched settings and tuned settings separately with the reason. Choose simple suitable wells for CI; do not hide implementation errors by changing tolerances or potentials.

For nested SCF, compare at least one representative looser/tighter inner eigensolver tolerance; distinguish its outer iteration count, actual inner iterations and inner failures. A direct nonlinear sweep entails one update per occupied orbital, whereas a single nested outer iteration may involve many Fock and Helmholtz applications. Compare **actual work** rather than only iteration counts. In particular distinguish:

- Hartree Poisson calls, exchange pair Poisson calls and optional/diagnostic Poisson calls; triangular occupied-pair optimization versus general fixed-Fock trial action.
- Helmholtz applications for preconditioning and any integral-equation diagnostic applications, plus noninteracting initialization counts separately.
- Total electronic energy, energy change, occupied block residual, subspace change, final energies, canonical residuals and orthogonality. Plot/store convergence against work counts and elapsed time where useful, as well as iteration number.
- Warmed wall time, setup/initialization cost, allocations, numerical live workspace estimates and peak measured process memory if practical; report timing convention, repetitions and hardware.

Do not impose a performance advantage for either strategy, or assume both converge identically from all initial states. If both converge to the same accessible solution, quantify agreement; a significantly different result under matched criteria should be investigated and explained. The primary output is evidence about convergence and achieved accuracy that will inform the default algorithm and later convergence research on full electronic structure calculations.

## 8. Testing, callable accuracy utilities and reproducible reports

Continue the approach established in Milestones 1 and 2: numerical accuracy is not only CI assertions; the user should be able to call public (or documented) accuracy test functions to evaluate the methodology for their own conditions. Reuse the existing accuracy utilities and add relevant HF ones, e.g. functions to check product/Fock Hermiticity and energy consistency, compare operator/reference or solver results at selected settings, and run representative model systems returning structured quantitative errors, convergence flags and timings. Keep these functions decoupled from plotting/printing; users should be able to specify grid, potential, mass style, quadratures, numerical type and solver settings where relevant. Adapt names/signatures to repository conventions; provide usage examples. Distinguish arithmetic consistency requirements from observed physical accuracy; set modest deterministic regression tolerances justified by independent references and precision, not by masking failures.

Suggested repository deliverables (adapt to real conventions):

- Focused HF tests, e.g. `test/test-milestone3.jl`, with reusable independent small-grid reference routines and registration in `test/runtests.jl`.
- Reproducible `benchmark/milestone3.jl` or equivalent small set of scripts with selectable systems, solver strategy, mass style, optional inner tolerance comparison, and output directory. Reuse the public HF/diagnostic API. Save compact machine-readable results and representative convergence histories in `benchmark/milestone3-results/` or equivalent. Large field datasets, orbital history, huge reference matrices and bulky generated logs should not be committed.
- Readable `docs/src/milestone3-results.md` and an RHF user guide (e.g. `docs/src/hartree-fock.md`). Record exact commands, checkout, grid/potential parameters, initial states, convergence settings, metric, quadrature, numeric type, boundary treatment, solver strategy, hardware, Julia/dependency and thread/BLAS settings. Document units, energy decomposition conventions, timing and memory accounting, successful and unsuccessful runs, and reference limitations. Summarize exact/lumped cross-evaluation and both SCF methods' convergence and application counts prominently.
- Update README, docs toc and examples to state what is actually validated: generic external-potential RHF on CPU using the new representation, with two strategies and numerical limitations. Do not claim production molecular HF/DFT, a general initial-state solution, validated virtual orbitals or magnetic/GPU response. Preserve still-useful legacy examples and clearly identify unvalidated or legacy paths.

Run project-environment `Pkg.test()` and documentation build where possible, retaining the validated CI-supported Julia LTS/stable versions (Milestone 2 was tested with Julia 1.10.14 and 1.12.7). Document actual test results and environment constraints, including any Julia versions not tested. No external-hosted CI success claim unless observed. Keep ordinary CI light and deterministic; longer accuracy/performance characterization belongs in opt-in scripts. Re-run relevant Milestone 1/2 regression tests; preserve Legendre integration reference path, physical unit checks, operator composition/adjoint conventions and generic operation-level numeric type support. Verify no unrelated regressions or dependency changes.

## 9. Legacy migration and master merge readiness

This is the last planned foundational milestone before the user reviews and merges the development branch to `master`. Review existing exports and duplicated top-level/QuantumSystem APIs and choose a coherent modern public interface. Port useful legacy RHF/operator regressions into the new framework before retiring any superseded functions. Where old functions remain useful for existing molecular, magnetic, GPU or distributed consumers not covered by this milestone, leave them clearly identified or preserve compatible wrappers; do not remove them just to force a cleanup or imply new-framework support. The goal is working, well-documented foundations, not removal of all old code. Report any technical debt and intentional API changes that remain.

Recommend a provisional default solver after comparing the actual results, with both strategies still explicitly selectable; the user will make the final selection after reviewing the data. Exact mass is the initial preferred/default numerical representation, subject to the measured trade-offs and inherited grid configuration. Do not change global defaults unrelated to this work. Do not merge the branch into `master`, rewrite history, force-push or make unrelated repository changes; leave it ready for the user's subsequent review and merge. Follow repository workflow for commits and tests.

## 10. Suggested work order

1. Inspect checkout and existing RHF/SCF implementation, metric/operator/kernel and solver APIs; record baseline tests and relevant prior measured results.
2. Implement/reuse consistent projected products and density construction, preserving the lumped path and unit conventions; test against independent small references.
3. Generalize fixed-block Coulomb/exchange and matrix-free Fock actions; add triangular occupied-pair block action and energy decomposition/trace/derivative checks. Adapt `SlaterDeterminant` and projected Fock/overlap helpers where needed.
4. Implement direct nonlinear residual-preconditioned SCF with frozen old block, current-Fock residual, orthonormalization, histories and canonicalization. Validate simplest two-electron case.
5. Implement nested SCF using the Milestone 2 eigensolver and shared Fock operator; expose inner controls and confirm matching addressed solutions. Shared result/verbosity semantics, deterministic initial-state convenience and restart.
6. Run focused operator/energy/SCF tests (including complex and type checks), independent small-grid references, and noninteracting/one-electron-identity/two-electron/multi-orbital model cases.
7. Complete the matched exact/lumped and solver-strategy comparisons, common exact-functional energy cross-evaluation and inner tolerance experiment; measure convergence histories, application counts and memory/time.
8. Prepare callable accuracy tests, guide, benchmark scripts/results and README updates; port relevant legacy tests; run the full suite and docs build; document limitations and merge readiness.

Adjust sequencing to isolate numerical issues and fit the actual implementation; do not broaden milestone scope. If an optional comparison is impractical, document what was attempted and why rather than fabricate data. Prioritize a correct, understandable and testable basic RHF implementation.

## 11. Acceptance checklist and handover

- [ ] Baseline and final test results recorded; existing Milestone 1/2 conventions, functionality and accuracy APIs preserved.
- [ ] RHF with generic static external potential works for even-electron closed-shell bound systems on supported Lobatto grids; old RHF components reused/modernized rather than duplicating working numerical primitives.
- [ ] Both exact and lumped mass styles use internally consistent projected density/products, potential application, Coulomb/exchange and matching brackets; correct kernel normalization and unit handling; independent small reference, Hermiticity and energy consistency tests.
- [ ] Fixed-occupied-subspace, matrix-free Fock and exchange operators usable on arbitrary compatible trial states; triangular occupied-pair block action tested including complex conjugation and application count; no production dense spatial matrices or persistent all-pairs field cache.
- [ ] Decomposed HF energy, trace identity for same block, self-Coulomb/exchange cancellation and two-electron identity, electron number, complex/unitary occupied-rotation and directional derivative checks.
- [ ] Both explicitly selectable SCF strategies work on representative stable model problems: nonlinear single-sweep residual update and nested fixed-Fock residual eigensolver; shared mathematical operators and common current-Fock outer convergence checks, independent inner controls.
- [ ] Explicit initial orbitals and documented convenient deterministic noninteracting initialization, with positive intermediate energy support from fixed negative preconditioner; no general initial-state or symmetry-selection claims.
- [ ] Structured result, occupied canonical energies, energy components, residuals, histories, convergence/termination status, documented maximum iterations and verbosity controls (quiet routine mode), predictable input-mutation semantics.
- [ ] Real and complex FP64, FP32 where practical, no unnecessary concrete FP64 assumptions; existing operation-level generic numeric/AD functionality retained, solver precision limits documented.
- [ ] Noninteracting parity, two-electron smooth well, four-electron anisotropic well and four-electron asymmetric double well tested. Independent discrete HF references where practical, honest distinction between solver parity and continuum accuracy. No symmetry study or large spatial convergence survey.
- [ ] Four-way exact/lumped and strategy comparison on representative cases, common exact-functional evaluation of reorthonormalized lumped solutions; report energy components, subspace/density differences, residuals and actual integration counts/time/memory, including inner tolerance comparison.
- [ ] Callable accuracy test functions, reproducible benchmark scripts, compact results, readable report and user guide/README; no fabricated data or universal physical HF accuracy targets.
- [ ] Existing legacy capabilities preserved as needed, migration limitations recorded; branch ready for review and later `master` merge, not automatically merged. No new out-of-scope features.

Provide a concise final developer handover with what was implemented, exact file paths for public examples, reports and benchmark scripts, reproduction commands, baseline/final test and documentation outcomes, achieved numerical accuracy/consistency, convergence and actual work of both SCF strategies, exact/lumped differences with cross-evaluation, memory accounting, suggested default (pending user review), limitations and any deviations from this specification. Distinguish measured results, theoretical estimates and future work. The user's main priority is a robust working basic RHF foundation and evidence about the accuracy and convergence of the new discretization and original HKQM nonlinear orbital-update methodology.
