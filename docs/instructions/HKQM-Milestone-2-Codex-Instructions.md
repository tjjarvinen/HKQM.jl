# HKQM.jl — Milestone 2: general bound-state Schrödinger eigensolver

## 1. Objective, scope and starting point

Complete the numerical and operator infrastructure needed to solve general isolated bound-state Schrödinger problems with the new HKQM.jl Green's function framework. The solver must optimize a user-supplied collection of initial quantum states together, return the corresponding lowest accessible bound eigenstates and energies, and provide useful convergence and accuracy diagnostics.

This milestone is about **establishing and characterizing a correct basic eigensolver**, not maximizing accuracy or performance yet. The longer-term goals are general numerical quantum mechanics, molecular HF/DFT and magnetic response calculations on large CPU/GPU grids (including 512³ points per state or larger). Do not restrict the architecture to a particular physical potential, electronic structure, Float64, or a particular accelerator vendor.

Repository: https://github.com/tjjarvinen/HKQM.jl. Work on the existing development branch `quantum_system` (singular). Inspect the actual checkout, repository instructions, current changes and CI before implementation. Incorporate more recent changes rather than resetting the branch. Milestone 1's integration work was reported in commit `56e030a3f803db6c5424ceb82b081d503d74641f`; the development branch subsequently had CI changes. Use that result as a reference, not as a required checkout.

Read the current versions of:

- `docs/src/milestone1-results.md`
- `docs/src/galerkin-kernels.md`, `docs/src/accuracy.md`
- `docs/instructions/HKQM-Milestone-1-Codex-Instructions.md`
- `src/submodules/HelmholtzKernel/` and `src/submodules/QuantumSystem/`, including the existing operator abstractions, grid and mass-matrix implementations, derivatives, integration/bracket routines, state helpers, high-level Helmholtz/Poisson wrappers, eigensolver and exploratory tests.
- `test/test-milestone1.jl`, `test/kernel-reference.jl`, `test/runtests.jl` and current benchmark scripts.

Start by running the existing tests and recording their status, Julia version, dependency environment and existing CI issues. Preserve Milestone 1 results. Do not mask failures or introduce unrelated dependency changes.

### Agreed work

1. Correct and improve auxiliary integration (optional leading tail correction, better default quadrature, measured comparisons).
2. Make mass-matrix style a property of the numerical representation; extend the existing representation-independent operator infrastructure and consistent bracket/norm operations.
3. Implement Lobatto stiffness-matrix kinetic energy and exact/lumped local potential operators.
4. Implement matrix-free, memory-bounded element-local Galerkin integration; reuse workspaces.
5. Implement a general multistate bound-state eigensolver accepting the supplied initial states.
6. Compare orthogonalization/rotation and Helmholtz preconditioning strategies; implement flexible convergence criteria, logging and structured results.
7. Validate basic physical solutions and measure their achieved accuracy, convergence, time and memory. Port useful legacy tests; prepare the new framework for retirement of superseded legacy code and later merge.

### Explicitly outside the milestone

Actual HF/SCF, DFT, magnetic-field Hamiltonian validation, singular nuclear potential methods, bubbles–cubes, fast multipoles, GPU kernels/performance tuning, a consistent Legendre kinetic operator (e.g. DG), systematic spatial basis convergence studies, DIIS or other advanced convergence acceleration. Simple configurable damping is allowed if useful. Keep these future extensions feasible, but do not implement them as part of this milestone. Do not treat high accuracy of the Milestone 1 Gaussian integration benchmarks as a promise of comparable eigenvalue accuracy.

## 2. Mathematical conventions and preservation of Milestone 1

Use the positive-kernel Poisson and modified Helmholtz conventions established in Milestone 1 (atomic units in the following formulas):

$$
(Pf)(\mathbf r)=\int\frac{f(\mathbf r')}{|\mathbf r-\mathbf r'|}\,d\mathbf r',\qquad
(H_kf)(\mathbf r)=\int\frac{e^{-k|\mathbf r-\mathbf r'|}}{|\mathbf r-\mathbf r'|}f(\mathbf r')\,d\mathbf r'.
$$

Thus $-\nabla^2P=4\pi I$ and $(-\nabla^2+k^2)H_k=4\pi I$ on full space for suitable sources. $H_0=P$ as a limit. The separated kernel is

$$
\frac{e^{-kr}}{r}=\frac{2}{\sqrt\pi}\int_0^\infty
e^{-k^2/(4t^2)}e^{-t^2r^2}\,dt .
$$

Retain the distinction between the raw Galerkin load and coefficients after projection. With the chosen one-dimensional mass matrices $M_x,M_y,M_z$, the true three-dimensional exact mass matrix is their tensor product $M$; never materialize it. Let $W$ denote the diagonal product quadrature weight matrix. Below, $M_s$ denotes the active inner-product/projection metric: $M$ for exact projection and $W$ for lumped projection. For Gauss–Legendre nodal elements, the exact mass matrix is already diagonal as established in Milestone 1. The physical unit and sign adapters remain at the high-level boundary.

Use independent kernel construction precision, storage precision, source type, scalar type and calculation/workspace promotion, as in Milestone 1. Do not unnecessarily introduce Float64 conversions. Preserve the Poisson limit, independent spatial axes, nonuniform elements, Unitful equivalence, raw/load semantics, complex and Dual support, and public accuracy APIs.

## 3. Auxiliary integration improvements

### 3.1 Leading tail correction

The Milestone 1 report shows that for sufficiently resolved smooth fields the remaining error from the auxiliary cutoff $T=t_{\max}$ dominates the accuracy. E.g. 24-node Lobatto, cutoff 8192 inverse bohr: Poisson maximum error $8.45\times10^{-9}$ and Helmholtz maximum error $2.62\times10^{-8}$; at 32768 these were $5.72\times10^{-10}$ and $1.76\times10^{-9}$. The observed values are close to the leading asymptotic term.

For a smooth interior source, the convolution with the narrow Gaussian has expansion

$$
\int e^{-t^2|\mathbf r-\mathbf r'|^2}f(\mathbf r')\,d\mathbf r'
=\frac{\pi^{3/2}}{t^3}\left(f(\mathbf r)+\frac{\nabla^2f(\mathbf r)}{4t^2}+\cdots\right).
$$

Therefore, for the positive Yukawa kernel the omitted large-$t$ integral has leading term

$$
\Delta H_kf \simeq \frac{\pi}{T^2}f,
$$

and next interior term $\pi(\nabla^2 f-k^2 f)/(8T^4)$. Poisson follows by $k=0$. The leading term is independent of $k$; do not differentiate it as if it were the entire exact tail. The next term is given for analysis of the remaining error, not a required derivative-based correction.

Implement an optional on/off leading correction in the new Galerkin framework:

$$
b_{\mathrm{corrected}}=b+\frac{\pi}{T^2}M f.
$$

Here $M$ is the **exact** polynomial mass matrix, even if the selected nodal projection is lumped. For exact projection the nodal correction is simply $\pi f/T^2$; for lumped Lobatto the corresponding nodal correction is $\pi W^{-1}Mf/T^2$. Legendre's diagonal exact mass makes the two paths coincide. Use a mathematically equivalent efficient implementation where appropriate, but do not confuse the exact mass with the active mass-lumped metric. Apply the projection only once. If exact mass data are not already retained on a lumped grid, provide the necessary structured mass action, without constructing a 3D matrix. Reuse workspace. Respect the raw positive-kernel normalization and native-coordinate inverse-length units.

The approximation assumes a sufficiently localized/smooth source and a cutoff large on the relevant source/element scales, including relative to $k$. Finite-domain truncation and element-interface nonsmoothness can change the higher-order asymptotics. Do not promise universal fourth-order tail convergence. Test boundary-localized or non-negligible-boundary sources and discontinuities/derivative jumps as relevant; document where the correction is not reliable. A smooth source far from the external boundary is the main intended case.

Use the existing public accuracy diagnostics to compare correction on/off for both equations and both mass projections. Keep the same spatial grid when studying the tail. Compare against analytic references and a sufficiently extended independent quadrature result; include more than one $k$ and source width. Characterize the resulting error floor and the possibility of fewer auxiliary nodes at the same accuracy. Verify raw load consistency, high-level units, complex and Dual input; differentiated source and $k$ weights remain correct for the chosen approximation.

### 3.2 Default auxiliary quadrature

Replace the historical default of three wide intervals, which the report found inadequate for representative smooth sources. Use the Milestone 1 segmented reference rule as the starting candidate (bounds in inverse bohr, counts listed per interval):

```
bounds = (0, 0.125, 0.5, 2, 8, 32, 128, 512, 2048, 8192)
counts = (20, 18, 18, 16, 12, 10, 10, 10, 10)
```

This has 124 quadrature points. Preserve the historical rule as an explicit reproducible option. Retain the ability to specify arbitrary valid auxiliary grids, independently scaled axes and construction precision. Convert the recommended physical rule consistently to native coordinates under Unitful use (including $k$, $t$ nodes, weights and cutoff); do not assume that numerical bohr values can be copied unchanged onto an Å grid. If the low-level API uses native inverse lengths, document how it relates to the high-level default.

Select/recommend the final default rule and whether to enable the optional correction by default based on measurements. Favor a reliable default over optimizing a single Gaussian. Document the relevant physical scales and known limits, and keep the user-facing accuracy functions available for selecting appropriate settings.

## 4. Representation-independent operator algebra and inner products

Reuse and extend existing Julia operator abstractions; inspect before introducing new types or names. Define operator expressions independently of their numerical evaluation. For example, expressions of the form

```julia
A = V * U + T
A * ψ
```

should be evaluated against the numerical representation of the supplied quantum state. The public mathematical interface for an operator should not require specifying mass-matrix style at every call. Read the selected grid configuration automatically. Prefer type-stable dispatch and reusable evaluation contexts/workspaces. Avoid unnecessary rewrites of working code.

### 4.1 Meaning of composition

Preserve addition, subtraction, scalar multiplication, application and operator composition, and adjoints where defined. Test that $(VU)\psi=V(U\psi)$ for **composition of the numerical operators**. A lazy expression may represent this composition without materializing operator matrices.

Distinguish operator composition from the pointwise product of local potential *functions*. In exact Galerkin projection, $P[V\,P(U\psi)]$ generally differs from $P[(VU)\psi]$ because an intermediate projection loses components outside the basis. Do not silently fuse projected operators into one pointwise product, and do not claim that commuting continuous multiplication operators must commute after independent projections. Provide clear operator/function semantics or constructors. A local potential defined by a function expression, including products of functions, may be evaluated directly on quadrature points. Do not reduce a general expression to original-grid nodal samples before choosing exact evaluation; that can lose information.

For adjoints, use the active metric $M_s$: the coefficient-space adjoint of $A$ is $M_s^{-1}A^\dagger M_s$. Do not interpret the Euclidean transpose of a general exact-projection operator as its physical adjoint. Only promise an adjoint for operators whose adjoint actions are supported. Preserve complex conjugation and full numerical type promotion.

### 4.2 Integration, brackets and normalization

A scalar field integral can continue to use quadrature weights, since $\mathbf 1^\dagger M f=\mathbf w^\dagger f$ for the represented polynomial (partition of unity). Inner products are different:

$$
\langle u|v\rangle_s=u^\dagger M_s v.
$$

Implement consistent brackets, norms, normalization, overlaps and orthogonalization based on the grid's active mass-matrix style. Exact Lobatto bracket operations use tensor-separable one-dimensional mass actions or equivalent element-local contractions; lumped operations retain the fast diagonal path. Legendre's two mass choices use the same diagonal inner product.

For example, the expectation of the Galerkin kernel $A=M_s^{-1}K$ is $u^\dagger M_s A v=u^\dagger K v$. Real symmetric load matrices yield self-adjoint projected operators under the matching metric. Do not use a lumped bracket with an exact-projection operator unless the mismatch is explicitly requested as a diagnostic, not as the physical inner product.

Check compatible grids/representations and units when combining states; reject invalid or incompatible operations rather than silently mixing metrics. Do not require storing a mass-applied copy of every orbital. Reuse workspaces, exploit the tensor product and use local contractions for scalar expectations where beneficial.

Test constant and polynomial integration, recovery of known overlaps, Hermiticity where expected, adjoint identities, associative application, normalization and orthonormalization; include independently chosen complex state pairs and Dual inputs. Use independent small matrix references rather than only testing two paths that share the same implementation.

## 5. Kinetic energy: Lobatto stiffness matrices

Lobatto is the primary basis for the new eigensolver. It includes shared endpoints and provides a continuous piecewise polynomial representation. Legendre remains supported as an independent/reference basis for integration and future singular-potential investigations; do not implement a new Legendre kinetic energy discretization now. Independent Legendre elements lack shared endpoints; merely assembling element-local derivatives would not couple their interface traces correctly. Reject unsupported Legendre eigensolver/kinetic requests clearly (do not silently give incorrect energies or remove the validated Legendre Green's function operations).

In atomic units for an electron, use the weak kinetic operator $T=-\nabla^2/2$. For one element,

$$
S^{(e)}_{ij}=\int_e L_i'(x)L_j'(x)\,dx.
$$

Assemble the one-dimensional global stiffness matrix $S$ from local matrices, including scale factors and shared endpoint contributions. The local form for an affine reference map is equivalent to $D_e^\dagger W_eD_e$, using local differentiation and physical quadrature. Compute derivatives and contributions locally before assembly, rather than averaging one-sided derivatives at shared nodes. For $n=p+1$ Lobatto nodes, the derivative product has degree $2p-2$, within the $2p-1$ exactness of Gauss–Lobatto quadrature. The same one-dimensional stiffness matrices serve both mass styles. Use stable basis evaluation and preserve precision and physical scaling.

With the active axis mass metric $M_{s,a}$ ($M_a$ or $W_a$):

$$
T_a=\tfrac12 M_{s,a}^{-1}S_a,\qquad
T= T_x\otimes I_y\otimes I_z + I_x\otimes T_y\otimes I_z + I_x\otimes I_y\otimes T_z.
$$

Equivalently the weak 3D stiffness form uses the active mass matrices on transverse axes. This distinction matters: for the lumped tensor-product method the transverse mass is lumped, while in the exact method it is exact. Use existing 1D factorizations/structured solves and tensor contractions; precompute sufficient 1D information and reuse it. Never construct dense 3D stiffness/mass matrices. Retain the code's high-level physical unit and mass conventions; if supporting general particle mass, replace the electron a.u. coefficient by the appropriate $a=\hbar^2/(2m)$.

Calculate the kinetic expectation independently using first derivatives,

$$
E_T=\tfrac12\int |\nabla\psi|^2\,d\mathbf r,
$$

for normalized states and negligible/appropriate external boundary contributions. For the discrete comparisons, use quadrature/overintegration consistent with the chosen transverse mass metric, evaluating each element separately. A separately overintegrated physical expectation is also useful to characterize mass lumping but must not be expected to equal a different discrete metric exactly.

Document the outer boundary treatment. The physical target is an isolated decaying wavefunction with a free-space Green's function, not an arbitrary finite-box hard-wall problem. The stiffness form without essential constraints has a natural boundary interpretation; if enforcing a boundary condition explicitly, make the treatment consistent for the discretized Hamiltonian, state representation and comparison tests. Do not silently treat an arbitrary nonzero boundary wavefunction as if its surface term vanished. Choose validation boxes sufficiently large that outer boundary effects are small and report boundary amplitudes where useful. A fixed finite box may introduce disagreement between separately discretized Green and differential operators; do not hide that by changing signs or normalization.

Tests: independent analytical derivative/kinetic energy (e.g. normalized Gaussian $\psi\propto e^{-\alpha r^2}$ has $E_T=3\alpha/2$ in a.u. on full space), local/assembled stiffness and endpoint contributions, nonuniform anisotropic elements, positivity of energy, metric Hermiticity (including complex tests), agreement between kinetic application, matching weak form, and independent local gradient integration. Include a small known polynomial or Dirichlet manufactured test where useful; this is not a request for a large systematic spatial convergence sweep. Keep general first-derivative APIs available for future magnetic response.

## 6. Local potential operators: matrix-free element-local Galerkin evaluation

Support local potentials both as callable functions (analytical or user-defined) and as numerical fields on the original spatial grid. Keep the representation-independent mathematical operator interface. For numerical fields, interpolate the available polynomial representation; for callable potentials, evaluate the actual function at the required points. Preserve units, scalar promotion and compatibility checks. Avoid evaluating a callable on the original grid and then losing information before exact projection.

### 6.1 Lumped path

Pointwise multiplication by nodal values, $v_i\psi_i$, is the natural fast lumped collocation path. It is self-adjoint under $W$ for real $v_i$. Preserve this path.

### 6.2 Exact path

The Galerkin load for a local potential is

$$
B_{ij}=\int L_i(\mathbf r)V(\mathbf r)L_j(\mathbf r)\,d\mathbf r,\qquad
\hat V=M^{-1}B.
$$

For a real potential $B$ is Hermitian and $\hat V$ is self-adjoint under $M$. A nonnegative potential yields a nonnegative expectation (using valid positive quadrature weights).

Do **not** construct the full 3D matrix $B$. For each element use an extended Gauss–Legendre quadrature and the tensor product of 1D interpolation maps $Q$ from original Lobatto nodes to those quadrature points:

$$
b_e=Q_e^\dagger W_{q,e}\,\mathrm{diag}(V_{q,e})Q_e\psi_e.
$$

Gather local state values, interpolate by three 1D contractions, evaluate/interpolate $V$ at those points, perform pointwise multiplication and quadrature weighting, and contract back with the transpose/conjugate transpose. Assemble all local loads at the shared endpoints, then apply the global separable exact mass inverse once. Include physical element scales. Local expectation values may be accumulated directly on the quadrature grid with conjugated test-state values, avoiding an extra global mass solve when only a scalar is needed. Ensure that this scalar path agrees with the matching operator/bracket evaluation. A constant potential must act as constant times the identity in both styles.

A degree-$p=n-1$ potential represented in the original basis contributes to a polynomial integrand of degree at most $3p$ per axis. The extended Gauss–Legendre node count is therefore

$$
q\geq\left\lceil(3p+1)/2\right\rceil.
$$

For $n=8,12,16,24,32$, the respective counts are $11,17,23,35,47$. Use this as a reasonable starting rule for represented potentials. Arbitrary callable/nonpolynomial potentials are not covered by this exactness guarantee; let the user configure the extended rule and report convergence/error limitations. Products of multiple callable potentials can have greater polynomial degree: evaluate the intended function and use a suitably chosen quadrature rather than assuming this guarantee still holds. Sharp interfaces should use adequate quadrature or explicit splitting where feasible; avoid promising exact integration of singular nuclear potentials. No singular nuclear-potential project is required here.

Do not require precomputed dense 3D potential matrices, nor automatic separated representations of arbitrary potentials. Separable/additive potentials may be exploited if the existing framework naturally supports them, but dedicated optimization is deferred.

### 6.3 Memory and parallelization requirements

Large basis support is a core design constraint. At $512^3$ each global Float64 array is 1 GiB and each ComplexF64 array is 2 GiB. Helmholtz/Poisson contractions already need multiple such arrays. Do not add a global extended quadrature grid or a global array of values on the extended points. A roughly $512^3$ grid of 16-node Lobatto elements (34 elements per axis gives 511 shared spatial points per axis) with 23 quadrature nodes would require about 3.56 GiB for **one** globally extended Float64 field. The local extended array is only $23^3$ entries (about 95 KiB). With intermediate contractions the estimated scratch is roughly 0.3–0.5 MiB per concurrently processed element, not a measured value.

Requirements:

- Process elements or configurable batches; temporary quadrature storage must scale with batch size and polynomial order, not total element count.
- Preallocate reusable typed scratch arrays. Share independent-axis interpolation matrices and local quadrature settings where appropriate. Avoid per-element/batch allocations inside repeated applications.
- Support a configurable batch size and a bounded workspace/cache policy (e.g. a user-provided maximum byte budget, with predictable behavior/rejection when it cannot be met). Do not allocate a dense matrix or unbounded cache as a generic fallback.
- Numerical potentials should normally interpolate on demand per batch. Static analytical/field potential caching on extended points may be optional and strictly memory-limited; default behavior must not cache the entire extended grid.
- Assemble local contributions at shared Lobatto faces/edges/corners exactly once per local contribution. Use a deterministic/safe CPU serial or parallel method; design for threaded and later GPU execution (element coloring, ownership/reduction, or appropriate atomics for supported types). A regular Cartesian grid admits 8-color element scheduling if useful. Do not introduce races or assume atomics exist for arbitrary Complex/Dual types.
- Use separable axis mass solves once after assembly; limit global permutations/copies and reuse the Helmholtz scratch buffers when lifetimes permit. Prefer an in-place API taking explicit destination and workspace. Do not overwrite the input state needed later without explicit aliasing contract.
- During an integral solver iteration the potential load/source is needed for Helmholtz. Arrange lifetimes to avoid unnecessary extra full-grid fields. If a global projection scratch is still needed, report it and share it with another compatible operation rather than duplicating.
- CPU implementation is required; the data layout/API and algorithm should be adaptable to future GPU kernels. No GPU backend or scaling benchmark at 512³ is required; analytical memory estimates at 512³/1024³ and measured smaller-grid scaling are sufficient. Make clear measured versus extrapolated values. Estimate resident inputs/outputs, global scratch, batch scratch, cache, per-state storage and shared axis matrices separately.

Test polynomial potentials versus an independently assembled small Galerkin reference, constant identity, nonpolynomial functions against independently converged quadrature, numerical field interpolation, nonnegative expectations for nonnegative potentials, Hermiticity and adjoints, nonuniform elements and anisotropic axes, shared-boundary assembly, batch size independence, complex and Dual support, unit scaling, and actual memory/allocations. Include representative smooth localized potentials in the solver tests.

## 7. General multistate bound-state eigensolver

### 7.1 Public interface and results

Reuse the existing state/eigensolver abstractions and exports where suitable. The agreed conceptual interface is:

```julia
result = eigensolve(H, initial_states;
    maxiter = 200,
    energy_tol = 1e-8,
    overlap_tol = 1e-6,
    residual_tol = 1e-6,
    rotation = :final,
    verbosity = 1,
    # documented energy / preconditioner and update strategy options
)

result.states
result.energies
result.converged
```

These names are suggested public API names, not an assertion about existing signatures. The numerical values above are illustrative, not mandatory fixed physical accuracy targets or permanently selected defaults. Follow Julia naming conventions and existing types. Choose/document practical defaults from the characterization.

The number $N$ of requested states is the number of input states. Return $N$ optimized candidate states and associated energies, sorted by final Ritz energy, with structured overall and per-state convergence/status information, iteration count, diagnostics and convergence history. Do not silently drop requested states. A convenience overload for a single state may be useful but not required; do not require a separate redundant state count. Make mutating/nonmutating behavior explicit. Default should not unexpectedly overwrite user inputs. Validate nonempty input, grid/representation compatibility, dimension/type/units, rank and finite initial vectors. Reject linearly dependent input with an informative diagnostic, or support an explicit documented recovery option; do not silently inject perturbations or symmetry-breaking noise.

The physical goal is the lowest accessible **bound** eigenspace. Initial states must have sufficient overlap with it. If inputs preserve particular symmetries, the solver can converge within those sectors. Do not claim global lowest-state completeness or break symmetry automatically. If fewer bound states are found than requested, report the actual candidate energies and status/nonconvergence; do not claim a positive-energy candidate is a physical bound state or infer rigorous absence of further states merely from an iteration failure.

Support general fixed, time-independent Hermitian Hamiltonians of the form $H=T+V$, where $V$ can be a local or nonlocal linear potential operator compatible with the general operator interface. Do not restrict to molecules or require a potential function only. The residual-preconditioned path may operate on the full Hamiltonian action. A direct integral update requires an explicit or structurally accessible nonkinetic operator $V$ with the matching free kinetic term; use existing Hamiltonian decomposition or an explicit documented option rather than misidentifying an arbitrary operator. For now focus on isolated bound states with a decaying wavefunction and physical potential tending to zero at infinity. Do not claim support for scattering states, unbounded confining potentials, general non-Hermitian eigenproblems or self-consistent density-dependent Hamiltonians.

### 7.2 Orthogonalize on every complete iteration

Optimize the states as a block, rather than independently converging each to the ground state. Let $\Psi$ denote the set of coefficient vectors (columns), with $\Psi^\dagger M_s\Psi=I$. Orthonormalize the initial states and after **every complete update sweep**. Use a stable metric-aware orthogonalization (e.g. reorthogonalized modified Gram–Schmidt or adequate block metric orthogonalization with rank checks). Avoid dense 3D matrices and metric-applied copies of every state. Include tests of nearly dependent and complex inputs. State updates can run sequentially with reusable scratch or in batches, but keep the mathematical iteration consistent: use the intended old orthonormal subspace for a simultaneous update, not partly overwritten states. Define precisely when orthogonalization, energy estimation, update, optional rotation and diagnostics occur.

Compute the small projected Hamiltonian

$$
\Lambda=\Psi^\dagger M_s H\Psi.
$$

Use its eigenvalues (Ritz values) in ascending order for energy diagnostics even if the large spatial states are not regularly rotated. Verify Hermitian consistency of $\Lambda$; do not silently discard significant imaginary or antisymmetric components. Allow justified cleanup of floating point noise. Final canonicalization rotates the states with the eigenvectors of the small projected matrix. The output energies must correspond to the returned rotated states.

### 7.3 Rotation strategies

Support the agreed configurable strategies:

- `:final`: no canonical Hamiltonian rotation of the large states until termination; orthogonalize every iteration.
- `:each_iteration`: Rayleigh–Ritz rotate the states each iteration.
- `:periodic`: canonicalize at a valid positive configurable interval, and always at the end.

For a noncanonical block use the subspace residual

$$
R=H\Psi-\Psi\Lambda,
$$

not a collection of individual residuals with diagonal energy expectations as if each column were already an eigenstate. After final canonicalization, also evaluate the individual residuals $r_i=H\psi_i-E_i\psi_i$.

With a common preconditioner, mathematically consistent block residual updates are equivariant under unitary changes of basis. Fixed common shift tests comparing rotation schedules should therefore show equivalent subspace behavior up to numerical effects; rotation costs/time can differ. Do not claim that repeated rotations necessarily improve physics or iteration counts. Orbital-specific energy preconditioning can change the iteration and is a distinct comparison. Avoid large unnecessary temporary arrays for dense orbital rotations (e.g. use reusable bounded spatial blocks where feasible). Include tests of phases, rotations and degenerate subspaces.

### 7.4 Helmholtz updates from negative preconditioning parameters

An initial Rayleigh/Ritz energy may be positive even for a potential supporting negative bound states. Do not require initial guesses to have negative expectations. Do not alter the physical potential, discard a compensating constant, or change the energy reference simply to make $k$ real.

In electron atomic units, for any $\mu<0$,

$$
(T-\mu)\psi=(E-\mu)\psi-V\psi,\quad k_\mu=\sqrt{-2\mu}.
$$

With the Milestone 1 **positive** Yukawa operator, define the kinetic resolvent

$$
G_\mu=(T-\mu)^{-1}=\frac{1}{2\pi}H_{k_\mu}
$$

in the continuous free-space setting. For a general coefficient $T=-a\nabla^2$, use $k_\mu=\sqrt{-\mu/a}$ and $G_\mu=H_{k_\mu}/(4\pi a)$, with the appropriate physical units at the wrapper. Keep the prefactor/sign even for wavefunction updates; normalization is not a substitute for checking it.

The **residual-preconditioned** block update is

$$
\Psi_{\rm new}=\Psi-\eta G_\mu R,qquad
R=H\Psi-\Psi\Lambda,
$$

with common negative shift and default trial damping $\eta=1$ unless evidence indicates another default. A positive configurable damping/step parameter or a simple well-documented safeguarded step is allowed. No DIIS, large residual history or advanced eigensolver acceleration is requested. Positive starting energies are compatible with this update; a positive converged eigenvalue is not evidence of a bound state.

Also support and compare the existing/standard **direct integral iteration** for the matching kinetic-plus-potential decomposition. For a common shift and a block,

$$
\Psi_{\rm new}=G_\mu\left[\Psi(\Lambda-\mu I)-V\Psi\right].
$$

For a canonical single column replace $\Lambda$ by $E_i$. When $\mu=E_i<0$, this reduces to $\psi_{\rm new}=-G_{E_i}V\psi_i$. For a damped direct iteration, mix the old state and this update explicitly. Do not omit the compensating $(E-\mu)\psi$ or block equivalent. Continuously, these direct and residual updates coincide, but the discretized free-space Green operator is not necessarily the exact inverse of the independently discretized stiffness operator (even for exact mass). They may converge to different discrete solutions. Compare them on representative fixed grids and report both residuals; do not force equality or hide the discrepancy. Use the residual-preconditioned method as a natural candidate default for the discrete Hamiltonian, but decide on the basis of results.

Expose two useful preconditioning/energy strategies:

1. **Fixed negative shift** ($\mu<0$, user-configurable): supports positive starting energies, remains applicable throughout the iteration and permits a common block preconditioner.
2. **Adaptive negative energy**: use negative Ritz energies when appropriate, with a documented finite strictly negative fallback for positive or near-zero energies. Validate all shifts, $k$, units and numeric types. Treat very small $|\mu|$ responsibly, with an explicit configurable safeguard if needed.

For canonical columns, individual adaptive shifts may follow their Ritz energies. For a noncanonical block (e.g. `:final`), use a mathematically justified common adaptive shift based on the Ritz spectrum, or apply state-specific shifts in a well-defined Ritz frame and transform back. Do not identify diagonal elements of a noncanonical $\Lambda$ with true independent eigenvalues. Document the precise choices and their costs. If individual shifts entail additional rotations, make this explicit. Compare fixed/common shifts and variable/orbital-specific shifts separately to avoid confounding rotation effects.

Choose sensible candidate shift defaults in a documented energy scale and unit convention; make the user able to override them. No guarantee of convergence from arbitrary initial vectors/potential or arbitrary shift is required. Handle failure/nonfinite quantities/ill-conditioning and maximum iteration exhaustion without falsely reporting success. Report preconditioning choices and any fallback/damping in history rather than silently changing the physical problem.

### 7.5 Convergence criteria and structured diagnostics

Include a user-defined maximum iteration count and at least the following optional, independently configurable convergence checks. Allow disabling a criterion (e.g. `nothing`); document which enabled criteria are required and make all enabled applicable checks necessary for success. Return explicit convergence and failure/status indicators regardless of logging level.

- **Energy change:** max absolute change in ordered Ritz eigenvalues between iterations (optional relative criterion if useful). Use proper physical energy units, even if large states have not been rotated. An energy-change tolerance does not measure true error versus an independent reference.
- **Subspace overlap:** for consecutive orthonormal blocks let $S_{ij}=\langle\psi_i^{(n)}|\psi_j^{(n+1)}\rangle_s$. Use singular values of $S$ or an equivalent principal-angle calculation. A suitable metric is
  $$
  \delta_{\rm subspace}=\sqrt{1-\sigma_{\min}^2(S)}.
  $$
  This is invariant to phases and unitary rotations within the block, and detects the worst changing subspace direction. For $N=1$ it is equivalent to a monotone function of the absolute overlap. Use stable evaluation near perfect overlap (e.g. projection-residual based calculation when needed), roundoff-aware clipping only for legitimate roundoff, not to disguise nonorthonormal inputs. A subspace cutting through a degenerate multiplet need not select a unique basis or even a unique subspace within the degenerate sector; document and test appropriately. Do not require individual state overlap agreement between arbitrary degenerate rotations.
- **Residual:** evaluate the subspace differential Hamiltonian residual $R$ in the matching metric and final canonical state residuals. Define absolute and relative metrics (with a safe denominator/reference scale and units), and make clear which norm/tolerance is used. Also measure the direct integral-equation residual with the unrenormalized, correctly scaled Green update so that a normalized fixed point cannot hide errors in the integral equation. For each solver formulation document the appropriate primary residual convergence criterion and separately report the other residual as a diagnostic of discretization consistency. Do not require two discretizations to have zero residual simultaneously or conflate a discretization discrepancy with solver nonconvergence. Report final accuracy limitations.
- **Orthogonality:** monitor $\|\Psi^\dagger M_s\Psi-I\|$ (clearly define the norm). Check it after initial/iteration/final orthogonalization. It is an invariant, not a substitute for convergence of the physical subspace.

Compute histories for enabled diagnostics and useful requested metrics, at minimum energy, overlap/residual information, orthogonality, shifts/strategy and timing/convergence information. Permit expensive optional diagnostics at documented cadences if necessary, but don't declare convergence based on stale or absent checks. Provide a structured result and concise summary. On max iterations or failure, return the available approximation with appropriate status if valid; distinguish invalid arguments from ordinary nonconvergence. Only mark bound-state success if the requested states satisfy the solver's declared criteria and are negative bound candidates with the intended physical energy reference.

### 7.6 Verbosity

Provide a user-facing verbosity toggle/levels, with a silent mode and useful interactive output. Suggested convention:

- `verbosity=0`: silent routine computation.
- `verbosity=1`: concise iteration summary (iteration, maximum Ritz energy change, subspace overlap error, primary residual and final status).
- `verbosity=2`: detailed per-state energies, changes, residuals, chosen shifts, orthogonality, iteration timings, as applicable.

Use a documented interactive default (suggested 1) and test quiet mode for routine operation. Return structured convergence history independently of verbosity; do not compute extra expensive state-wide metrics or force future GPU-to-CPU copies solely to print. Route output through an appropriate Julia logging or IO mechanism; avoid unconditional printing. If necessary distinguish warnings/errors from routine verbosity; failure status must remain available silently.

### 7.7 Solver memory and number types

At 512³, ten FP64 wavefunctions already occupy 10 GiB. Preserve sequential state updates with a shared Helmholtz workspace; expose controlled batching/parallelism only if feasible. No requirement to hold all per-state preconditioner workspaces, residuals, or a long history of wavefunctions simultaneously. Maintain required old/new block semantics and compute subspace overlaps with existing buffers when possible; account explicitly for two state blocks or other unavoidable additional memory, do not claim zero extra orbital storage if needed. Projected Hamiltonian, overlap and rotations involve only small $N\times N$ dense matrices (state-domain data may still be large). Consider efficient bounded spatial blocking for rotations and orthogonalization and avoid materializing a metric-applied copy of every state. Prefer short-lived/reusable buffers; track actual peak usage and report per-state and global memory.

Maintain real and complex FP64/FP32 eigensolver paths and mixed-type correctness where supported. Do not unnecessarily demote scalars or use concrete Float64-only state buffers. Preserve generic types in all numerical operators and AD through source/$k$, mass projections, stiffness, and local potential evaluation; include representative ForwardDiff and Complex{Dual} tests of operations. Full differentiation through iteration counts, eigenspectrum canonicalization or degenerate eigenspaces is not a requirement, nor is a dedicated FP128 eigensolver. Do not add unnecessary dependencies just to claim general precision; document limitations of small-matrix linear algebra and use reasonable generic fallbacks when practical.

## 8. Validation systems and characterization (not universal accuracy thresholds)

The user wants to know how much accuracy is achievable and how the different algorithms behave, rather than requiring particular physical eigenvalue tolerances for milestone acceptance. Use representative fixed grids, independently known reference data, honest numerical errors and convergence histories. **Do not run a systematic spatial-basis/order/element-width convergence study in this milestone.** Use modest routine regressions and selected longer characterization runs, not an exhaustive Cartesian product of parameters.

### 8.1 Manufactured smooth bound state

Select a smooth known wavefunction with a negative energy and a compatible localized/decaying finite potential, not an unbounded oscillator artificially shifted for the Helmholtz equation. As a suggested analytic example, in a.u. choose $s=\sqrt{r^2+d^2}$ with $d>0$, $\psi=C e^{-\kappa s}$ and $E=-\kappa^2/2$ for $\kappa>0$. Define

$$
V(r)=E+\frac{1}{2}\frac{\nabla^2\psi}{\psi}
=-\frac{\kappa^2d^2}{2s^2}
-\frac{\kappa}{2}\left(\frac3s-\frac{r^2}{s^3}\right).
$$

This potential is smooth and finite at $r=0$, tends to zero at infinity, and the nodeless bound wavefunction is known. Its tail is not compactly supported; choose a box with negligible wavefunction boundary error and document normalization/reference treatment. Equivalent well-justified manufactured smooth bound states are also acceptable. Independently verify the analytic solution rather than relying solely on the same operator implementation used by the eigensolver. Compare energy, phase-aligned normalized wavefunction/overlap, and both residual definitions. Include a positive-energy initial trial state and check the fixed negative preconditioner.

### 8.2 Finite spherical potential well

For example $V(r)=-V_0$ for $r<R$, zero outside, with radius/depth chosen to support several states. Use independent radial matching/semi-analytical reference energies (include the angular momentum and degeneracy labels if possible). The discontinuity on the spherical interface is a useful stress test for local potential quadrature. A fixed Cartesian grid may not resolve that interface exactly; document the quadrature treatment and observed error, rather than treating this as an accuracy threshold failure.

Deliberately test the effect of symmetry and starting subspaces:

- Several independent radial/s-like trial functions can stay in their symmetry sector; compare to the accessible radial states, not blindly to the globally lowest eigenvalues.
- Use s-like plus p-like trial functions ($x f(r),y f(r),z f(r)$) for a well chosen to support the corresponding low multiplet; include complete degenerate groups where natural.
- Use deliberately mixed-symmetry initial functions to examine access to the lowest bound states. No automatic random symmetry breaking.
- For degenerate states compare the subspace and multiplicity, not an arbitrary canonical orbital orientation. Record the numerical splitting caused by the Cartesian discretization. Continuous rotational symmetry is not in general exact on the discrete Cartesian grid; do not overstate conservation.

### 8.3 Cutoff harmonic oscillator

Use a finite harmonic well with zero exterior potential, e.g.

$$
V(r)=\begin{cases}
\tfrac12\omega^2(r^2-R^2),&r<R,\\
0,&r\geq R.
\end{cases}
$$

This is a physically defined localized well, not an arbitrary energy shift of the unbounded oscillator. Choose parameters having multiple bound states, and use an independent radial numerical calculation or another well-documented reference, converged enough to interpret the measured error. The usual harmonic-oscillator spectrum is not exactly the spectrum of the cutoff well. Report which reference method and tolerances were used. Exercise multiple states and both mass styles.

### 8.4 Asymmetric double well

Use a smooth asymmetric localized double well (e.g. sum of displaced attractive Gaussian wells with slightly different depth), chosen so that two or more bound states are supported and at least a pair of eigenvalues are closely spaced if feasible. Compare convergence of rotation and shift strategies. Use an independent high-quality numerical reference where practical. A sufficiently small explicitly assembled discrete generalized eigenproblem can additionally provide a solver-only reference on the same grid: distinguish it from an independent continuum solution and do not present discrete parity as physical accuracy. If a fully converged continuum reference is impractical, report that limitation honestly.

### 8.5 Accuracy and convergence reporting

For each representative case record physical potential parameters, units, box and boundary treatment, grid/basis, mass style, auxiliary rule/tail correction, potential quadrature, numeric types, input guesses/symmetry, solver/update/rotation/shift settings, damping/cadence, convergence criteria and achieved status. Report:

- Ritz energies, physical energy errors compared to independent reference where known, and degeneracy splittings.
- Normalized wavefunction errors/absolute overlaps or principal angles to the reference eigenspace, using a defined metric. Do not penalize arbitrary phases or rotations within a degenerate multiplet.
- Both differential and integral-equation residuals, subspace overlap evolution, orthogonality and energy changes. State scaling/units/timing of metrics and final canonical residuals.
- Total iterations, actual Helmholtz applications (including per-state count and any extra diagnostic applications), convergence histories, terminal reason and any positive-energy/nonconverged candidates.
- Kernel setup, local potential setup/application, kinetic, projection, orthogonalization/rotation and total solver times where feasible. Report warmed timing conventions, thread/BLAS settings, Julia/dependency versions, hardware and measured memory/peak scratch. Include reproducible memory estimates for 512³ and larger grids without requiring those grids be run.
- Comparison of exact vs lumped, correction on/off and relevant rotation/shift/update strategies. Keep comparisons at fixed physical parameters and spatial resolution; do not confound preconditioning and rotation. Use matched initial states/convergence definitions where possible, noting residual differences between formulations.
- Document adverse cases: poor initial guesses, positive initial Ritz energies, near degeneracy, intentionally inaccessible symmetry sectors, rank deficiency and maxiter exhaustion. Nonconvergence is a result, not a reason to fabricate a passing solution.

CI regression tolerances should be set from independent reference correctness, sensible scales and observed/reproducible accuracy for small fixed cases. Include justified assertions for arithmetic/invariants (constant potential identity, symmetry, positivity, metric orthogonality, known overlaps, units, type promotion) and basic solver convergence/reference agreement where appropriate. No universal required eigenvalue error or physical wavefunction accuracy threshold is imposed. User-facing tolerance defaults are algorithmic convergence controls, not guaranteed continuum accuracy. Show failures and limitations; do not tune a single case or relax assertions to hide defects. No systematic spatial-resolution survey is required now.

## 9. Development, testing and reproducible reports

Use focused test files and document the new APIs. Keep routine CI tests small, deterministic, and supported on established Julia versions (at least the stable versions used successfully in Milestone 1 where practical). Longer solver/performance characterization belongs in separate benchmark scripts, not routine CI. Use exact numeric-type, complex, forward-mode and independent physical unit checks where relevant, without claiming full differentiability of the eigensolver. Exercise distinct x/y/z sizes, nonuniform Lobatto elements, batch invariance, the Legendre integration regression path and explicit unsupported kinetic/solver cases. Test silent and verbose modes and result shape, criteria disabling, maximum iteration exhaustion, invalid negative shifts/invalid input and returned-energy ordering.

Suggested reproducible outputs (adapt to repository conventions):

- Test files for tail, operators, stiffness, local potentials and eigensolver.
- A `benchmark/milestone2.jl` or small set of scripts with selectable cases and output directory, reusing public API and structured results.
- Small machine-readable summaries (CSV/JSON/equivalent) and a readable Markdown report, e.g. `docs/src/milestone2-results.md`, with mathematical conventions, settings, reproduction commands and quantitative results. Keep full wavefunction histories, large generated tensors/trajectories and bulky logs out of the repository.
- Documentation examples for supplying analytic and numeric potentials, combining operators, choosing grid/mass settings, configuring auxiliary and potential quadrature/tail, single/multistate solver usage, selecting rotations/shifts/update, choosing verbosity/silent mode, interpreting diagnostics, and expected memory scaling. Include limitations and Unitful examples.
- Public accuracy functions and documentation from Milestone 1 continue to work. Preserve real kernel storage for complex/Dual sources, genuine Float32 operations where appropriate, and compatible mixed precision. Do not promise performance guarantees for generic fallback paths.

Record initial and final test/CI outcomes; fix new-framework issues revealed by the work and explain remaining unrelated pre-existing failures. Run `Pkg.test()` from project environment and build documentation where possible. If an environment/CI version cannot be tested, distinguish untested from passed. Do not introduce unnecessary dependency bounds changes or remove working functionality to obtain green tests.

## 10. Legacy migration and branch handover

Milestone 2 is intended to make the new numerical framework suitable to replace the superseded legacy Poisson/Helmholtz and single-particle infrastructure and prepare the overhaul for merge to `master`. Keep the old implementation during development where useful as an independent comparison. Port useful legacy numerical and operator tests into the new framework before retiring superseded code. Review exports, examples and documentation for stale calls, and document migration/intentional API changes.

Do not silently remove still-useful HF, DFT, magnetic, Legendre-reference or other capabilities simply because their new-framework validation is planned for later. If a legacy component cannot be retired without dropping functionality outside this milestone, leave it clearly identified and report what remains; do not implement unrelated features solely to remove it. Only remove code that is demonstrably superseded, and do not leave duplicated untested paths that claim to be ready.

Update the README to accurately describe the new validated Green's function and general Schrödinger capabilities (and their limitations). Do not claim production molecular HF/DFT or GPU validation from this milestone. Leave the branch ready for review, with the final test and characterization results, and recommend merge to `master` after satisfactory review/validation. Do not merge/push destructively or make unrelated repo changes; follow the user's repository workflow.

## 11. Suggested work order

1. Inspect checkout and existing public operator/state structures; baseline tests/CI. Preserve numerical conventions.
2. Implement optional tail correction and improved configurable default, compare using Milestone 1 diagnostics.
3. Update grid-aware inner products/operator algebra, adjoint semantics and generic state operations.
4. Implement assembled Lobatto stiffness and independent kinetic validation.
5. Implement local potential exact/lumped paths with element batching and explicit workspace limits; test against small independent references.
6. Finish multistate solver interface, orthogonalization, projected Hamiltonian, block/individual residual and fixed-negative preconditioned iteration. Verify one and several simple states.
7. Implement/compare rotation strategies, adaptive shift, direct integral iteration and convergence/verbosity/history; validate positive-energy starting cases and symmetry limitations.
8. Run validation systems and measured characterizations, review memory and documented defaults. Port legacy tests and conditionally retire superseded code only once validated.
9. Complete documentation, run final test suite and write handover.

The sequencing may be adjusted to fit the existing implementation and isolate errors. Prioritize a correct, understandable basic solver first. If a particular advanced combination is impractical, identify the limitation and show evidence rather than adding unneeded acceleration or claiming completion without results.

## 12. Acceptance checklist and handover

- [ ] Existing new-framework tests and accuracy APIs preserved; baseline and final test/environment results documented.
- [ ] Optional leading tail correction with correct raw-load semantics for exact/lumped, Poisson/Helmholtz; error, cost and limitation comparisons; improved default quadrature documented.
- [ ] Grid-driven, representation-independent operator application/composition, matching bracket/norm/orthogonalization, correct supported adjoints and numerical types.
- [ ] Lobatto assembled stiffness matrices and tensor-separable kinetic operator for both mass choices; independent energy/Hermiticity/positivity tests, boundary handling documented.
- [ ] Legendre Green's functions retained; unsupported Legendre kinetic/eigensolver behavior explicitly documented.
- [ ] Exact matrix-free local potential operators, fast lumped path, analytic and numerical fields, configurable extended quadrature, safe bounded element batching and workspace reuse; no global extended grid or dense 3D potential matrix.
- [ ] Public multistate solver accepts $N$ initial states and returns $N$ candidate states with sorted Ritz energies, convergence/status and history; every sweep orthogonalized, no unrequested symmetry-breaking.
- [ ] Final/every-iteration/periodic rotation, fixed negative and adaptive preconditioning options; valid positive initial energy handling without physical potential shifting; direct integral and residual-preconditioned update comparisons.
- [ ] Max iterations, energy change, rotation-invariant subspace overlap and appropriate residual criteria configurable; silent/summary/detailed verbosity independently of stored diagnostics.
- [ ] Basic physical validation with manufactured solution, finite spherical well, cutoff harmonic well and asymmetric double well, including accessible-symmetry/degenerate-state tests and honest reference error reporting.
- [ ] Reproducible runtime, convergence and memory results; documented large-grid memory model and recommended defaults based on results, no new GPU requirement.
- [ ] FP64/FP32 and complex state/operator handling, generic numerical promotion and relevant operation-level AD retained; limitations documented.
- [ ] Useful legacy tests ported; superseded code retirement and README/docs update consistent with actual supported functionality; branch ready for review and subsequent merge.
- [ ] No unrelated feature development or fixed universal physical accuracy claims.

At handover, provide a concise developer summary of changes, commands and test outcomes, public interface examples, measured accuracy/convergence and performance results, memory estimates and measured allocations, recommended defaults, unresolved issues and any deliberate deviations from this specification. Include the exact file paths for reports and reproducible scripts. The user is particularly interested in the achievable accuracy on the fixed validation cases, effects of rotation/preconditioning choices, and whether the basic eigensolver works without DIIS. State clearly what has been measured, what is theoretical/extrapolated, and what remains for later milestones.
