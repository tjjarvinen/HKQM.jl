# HKQM.jl — Milestone 9: Documentation, tutorials and scientific examples

**Implementation instructions for Codex**  
**Target:** HKQM.jl, following Milestone 8 (PR #138, reviewed master commit `b79cefd`; inspect actual checkout before starting).  
**Purpose:** Present HKQM as a research platform with a concise tutorial-oriented manual, a rigorous account of its distinctive numerical methodology, and a scientifically meaningful magnetic-current flagship example. Prepare the material for the subsequent v0.3 release and eventual methodology paper, without freezing the evolving API or undertaking a full publication study.

## 0. Scope, audience and working principles

The project author has approved the scope below. The intended users are **computational and theoretical chemistry researchers**. Assume they understand the Schrödinger equation, HF, KSDFT, molecular magnetic response and current-density analysis; do not write an introductory electronic structure or aromaticity textbook. They may not know Green's-function theory, tensor-product numerical integration, or how these methods are used to solve electronic structure problems. Introduce Green's functions from first principles, and explain the mathematical and numerical machinery in a progressive way.

The overarching principle is: **assume familiarity with the physical equations, not with the numerical method used to solve them.**

- Keep public usage documentation short, tutorial-style and easy to maintain. Avoid exhaustive API reference, lengthy parameter catalogs, repetitive explanations and unstable implementation minutiae.
- Give the theory adequate depth and explicit mathematics, including approximations and limitations; the project explores a different method of electronic structure, and the theory is an important scientific deliverable.
- Preserve detailed milestone evidence outside the published manual. Do not lose research data or historical limitations in simplification.
- Use the modern Galerkin interfaces exclusively in public tutorials. Preserve existing scientific capabilities and regression coverage. Legacy retirement and release/version changes are separate work.
- Make the six-center Gaussian-potential ring the flagship example. It must produce actual magnetic-current results, not just demonstrate function calls or use manufactured visualization fixtures.
- Primary DFT functional for this example is **B3LYP**, alongside restricted HF. BLYP is an optional selectable alternative and may be used experimentally for initialization or reducing computational cost. Do not require a separate BLYP study or automated initialization pipeline.
- CPU execution on ordinary researcher desktop/laptop hardware is the primary use case for the flagship. Allow GPU use via current public backend interfaces; no GPU-only dependency for ordinary examples.
- Work from the actual source and tests; examples and equations in this plan describe intended content, not authority to assume an unsupported API. Correct documentation inaccuracies rather than change scientific algorithms to match stale docs.
- Do not silently hide convergence failures, substitute different physical models, change reference energy conventions, or present estimates and projections as measured results.

### Repository reference points

Inspect `README.md`, `docs/make.jl`, `docs/src/index.md`, `guide.md`, `theory.md`, `milestone8-api.md`, `galerkin-kernels.md`, `bound-states.md`, `hartree-fock.md`, `density-functional-theory.md`, `isolated-systems.md`, `magnetic-calculations.md`, `visualization.md`, `gpu-electronic-structure.md`, `accuracy.md`, `different-variables.md`, and the milestone reports. Paths are relative to the repository root or `docs/src` as appropriate. Inspect `examples/magnetic-ring.jl`, `magnetic-models.jl`, the isolated and GPU examples, and test/benchmark dependencies on those scripts. Examine the actual `HelmholtzKernel` and `QuantumSystem` modules and plotting extension, including the integration primitives, solver and magnetic-response implementation, and relevant regression tests. Retain the previous implementation instructions and scientific references.

Suggested order: inventory and baseline tests; documentation organization and theory; examples and early small-grid checks; start longer ring calculations as soon as the driver is ready; produce real result figures; build and validate final documentation and report results. Do not run costly calculations in every documentation build or routine test run.

## 1. Documentation architecture and repository organization

Proposed public navigation (adapt filenames where sensible, remove duplicated material):

1. **Introduction** — project goals, distinctive features, current capabilities and limits, installation and pointers to tutorials.
2. **Getting started** — a first Green's-function calculation, grid construction, basic states/fields/operators, short examples.
3. **Electronic structure** — custom Hamiltonians, isolated atomic/molecular systems, RHF and DFT, initialization/restart and results.
4. **Magnetic currents** — finite fields and response, current components, orbital groups, circulation and integration; flagship ring workflow should be easy to find, preferably its own clearly labeled tutorial within this section.
5. **Visualization** — short Makie and ParaView workflow using real examples.
6. **Numerical settings** — accuracy diagnostics, grid refinement, quadrature and mass metric, data and storage types, memory and GPU/Libxc policy.
7. **Theory** — logically ordered subpages, outlined in Sections 3–5 below.

This is a structure, not a requirement for seven exactly named files. Use subsections instead of standalone pages when content is brief. Important constraints: minimal navigation overhead, no milestone-by-milestone public organization, no extensive API catalog, and good links between practical examples and their theoretical background.

Move the eight historical reports out of the Documenter source tree into a dedicated development folder, e.g.:

```text
docs/
  make.jl
  src/                    # public manual and theory only
examples/
  README.md
  poisson-helmholtz.jl
  electronic-structure.jl
  magnetic-ring.jl        # flagship
  gpu-electronic-structure.jl
development/
  reports/                # milestone1-results.md ... milestone9-results.md
  instructions/           # previous and current Codex plans
benchmark/                # preserve raw measurements and reproducibility scripts
test/                     # regression and validation fixtures
```

Preserve reports and prior instructions in full. Fix relative links in both directions, including links to benchmark outputs/scripts, and any references affected by moves. If reports link to old docs filenames, update paths or preserve context as historical. Do not rewrite past scientific results to match later settings or claim they were rerun. Remove milestone reports from the rendered manual, not just the navigation (Documenter may process unlisted Markdown files). Provide one concise link to development reports and benchmark material on GitHub. Retain useful M8 migration information in development material, or integrate only currently relevant material into tutorials. Keep test/benchmark helper scripts usable when moving or removing old examples. Legacy-only examples/documentation should no longer masquerade as modern tutorials; archive or relocate material still useful for historical reproduction.

Update README: brief introduction, install instructions, a representative **actual calculated six-center ring current figure** when available, link to flagship tutorial, links to theory and examples. Avoid presenting a model as benzene or promising unverified performance. Keep legacy top-level API caveats accurate until final release cleanup.

## 2. Short tutorial-style user guide

Teach through runnable examples, with rationale for key decisions. Prefer public accessors and keyword syntax, and default settings when appropriate; explain nondefault choices that matter for scientific results. Distinguish default values from recommendations, and explain why coarse smoke-test configurations are not necessarily acceptable for research.

### 2.1 Getting started / grids / state and field basics

- Correct imports for modern modules at the current revision (`HKQM.HelmholtzKernel`, `HKQM.QuantumSystem`, selected plotting/export functions from HKQM); do not inadvertently use legacy top-level names.
- Install/test instructions and basic execution. Remove stale distributed worker/extension instructions unless verified relevant to the modern path.
- Manual box and element construction, automatic grids for isolated systems, physical units, `npoints` versus polynomial degree and unique nodes, shared Lobatto endpoints. Note that symmetric-box length is the full side length.
- Short scalar-field and wave-function examples, norm/integration, scalar versus vector data, callable versus sampled potential, pointwise field products versus projected operator application. No need to enumerate all types and methods.
- Explain exact mass default and explicit lumped alternative, and coordinate/storage precision choices.

### 2.2 Electronic structure and properties

Cover a custom potential with the one-particle solver (a short snippet or part of a tutorial is sufficient), then one simple AtomsBase molecule (H2 preferred) with a clearly stated nuclear model, RHF and DFT. Show how the same calculation is configured and inspected using common public interfaces:

```julia
# Illustrative public workflow; verify against the actual checkout.
eig = eigensolve(H, 1; grid, initial_states=seed)
hf = rhf(H, 2; grid, initial_states=eig)
ks = dft(H, 2; grid, initial_states=hf, functional=:b3lyp)
get_states(ks)
orbital_energies(ks)
electronic_energy(ks)
total_energy(ks)
isconverged(ks)
F = fock_operator(hf)
K = kohn_sham_operator(ks)
```

Show how to inspect density, occupation, residual and termination status, and extract/apply a frozen operator to compatible states. Explain trial-state symmetry, number of candidates versus electrons, physical versus numerical units, and restarting from an earlier result. Explain the difference between energy of the external-potential model and molecular total energy including nuclear repulsion. Keep nuclear-model alternatives and advanced SCF settings as short pointers, with details in theory/numerical settings. Do not silently normalize or plot failed results as solutions.

### 2.3 Magnetic currents and visualization

Introduce the interface using the six-ring example in Section 7. Briefly distinguish finite-field current density from derivative current response. Show physical field direction, result-based response, residual diagnostics, orbital selection, current components, local circulation and coordinate-based flux integration. Explain the element-face restriction in the integration interface versus display interpolation. Use Makie weak dependency and any supported backend; no mandatory Makie dependency for running electronic calculations. Use core WriteVTK export, actual nonuniform coordinates and physical-scale metadata. Include instructions to view currents in ParaView and interpret units; do not claim a GUI was tested if only reader/filter tests were performed.

### 2.4 Numerical settings and execution

Concise explanations of box, element width and polynomial order refinement; auxiliary integration tuning; exact/lumped mass; `poisson_accuracy` and `helmholtz_accuracy`; solver status and tolerances; actual precision support and Libxc capabilities; memory estimates and scoped workspace limits using `MiB`, `GiB` etc. Include one example of CPU-to-device workflow and explicit native/staged Libxc policy. Device-array type selects backend by default; CPU staging only when explicitly requested, missing native library diagnosed rather than silently falling back. Do not claim a global memory cap. CPU-resident Green-only offloading is still deferred. Give practical instructions with optional dependencies, not all internal switches.

## 3. Theory I — Green's functions and continuous formulation

Use existing `docs/src/theory.md` as the pedagogical foundation, retaining useful derivation order, but check and correct all signs, factors and methodological claims. Begin from the general linear equation and definition of Green's function, including relevant boundary/asymptotic conditions. Explain why free-space kernels are natural for isolated systems and how a finite integration box approximates the full source domain.

Derive the Poisson equation, electrostatic integrals, modified Helmholtz equation, and integral representation for negative-energy bound-state Schrödinger problems. In modern notation distinguish:
- normalized inverse of `-Δ` or `-Δ+k²`;
- positive Coulomb/Yukawa convolutions with `1/r` and `exp(-kr)/r`, for which the corresponding differential operator gives `4π f`;
- electrostatic potential from signed charge density and electron potential energy;
- SI versus atomic-unit prefactors and `apply_*` versus `solve_*` conventions.

For a bound state with E < 0 and exterior potential zero, explain k = sqrt(-2mE)/ℏ and the factor -m/(2πℏ²) multiplying the positive Yukawa kernel applied to Vψ. Distinguish this exact integral identity from the fixed negative resolvent shift actually used by the modern residual solver. For nonlocal or magnetic terms use a general nonkinetic action rather than implying all operators are local. If discussing oscillatory Helmholtz, distinguish it from the real decaying modified Helmholtz kernel used in the code.

Derive the common separable kernels using the Gaussian integral:

```math
\frac{1}{r}=\frac{2}{\sqrt{\pi}}\int_0^\infty e^{-t^2r^2}\,dt,
\qquad
\frac{e^{-kr}}{r}=\frac{2}{\sqrt{\pi}}\int_0^\infty
e^{-k^2/(4t^2)}e^{-t^2r^2}\,dt.
```

Explain separation in Cartesian coordinates, the single shared auxiliary variable, common Gaussian factors for both PDEs, the additional Helmholtz weight, and the logic of sequential tensor contractions. Remove the old unsupported complexity assertion that the calculation reduces from N³ to 4N. Define problem size and operation counts precisely; e.g., for dense equal-sized global axes of length n and q auxiliary points, three mode contractions per point scale as O(q n⁴) compared with O(n⁶) for a general dense 3D operator action, with appropriate qualifications for precomputation, memory, rectangular axes and any optimized algorithms. Do not assert end-to-end solver asymptotics solely from a kernel action count.

## 4. Theory II — Modern basis, Galerkin framework and integral evaluation

### 4.1 Basis and discrete operator formulation

Explain Lagrange cardinal polynomial basis, Legendre and Lobatto nodes, physical element mapping and Gaussian quadrature, continuity and sharing of Lobatto endpoint coefficients, independent axis layouts and local polynomial degrees. Distinguish interpolation basis from quadrature. Show a diagram or small worked representation of global nodal coefficients (three axes) rather than the old six-index tensor layout. Use consistent indices and coordinate units.

Define an axis mass matrix and stiffness matrix from basis integrals; introduce the 3D tensor-product metric, weighted inner products and normalization. Explain exact mass, diagonal lumped mass, and weak derivatives/kinetic energy. State the actual boundary treatment and distinguish weak Galerkin kinetic energy from averaged nodal derivative traces used for analysis, and finite-box versus free-space Green operations. Legendre grids and their supported use cases should be accurately distinguished from the Lobatto electronic structure path.

Define the Gaussian weak factor for each axis:
```math
T_{ij}(t)=\int\!\int b_i(x)e^{-t^2(x-y)^2}b_j(y)\,dx\,dy.
```
For the positive Coulomb/Yukawa kernel the global load is the auxiliary weighted sum of the three axis contractions (with the verified 2/sqrt(π) normalization and Yukawa weighting). Express load assembly and projection separately: b = G_k f, u = M⁻¹ b. Show implementation correspondence (`poisson_load!`, `helmholtz_load!`, `project_load!`, full allocating/mutating application). Discuss why mass projection is necessary, and why projected multiplication and successive operator composition differ from pointwise field products. Explain projected local multiplication via element-local quadrature, mass-metric adjoints and its implications for HF/XC/current calculations. Correct any ambiguous normalization from legacy documentation.

### 4.2 Numerical integral construction — important methodological content

Dedicate a substantial, readable theory page or subsection to the new integration methodology established in M1. Derive it **top-down**, from the needed double integral and element-pair block to the lower-dimensional primitive integrals, coefficient assembly and final operator. Inspect `newkernels.jl`, `integrations.jl`, `geensfunctions-new.jl`, element construction and tests; do not invent a recurrence, normalization or integral bounds. Use the same definitions consistently throughout and show the actual implementation correspondence. Include:

- Global basis and element-pair restriction; local coordinates for stable polynomial representation on physical intervals.
- Polynomial expansions and coefficients; stable basis transformation/construction, including the role of high precision.
- Reduction of double Gaussian-polynomial integrals to required one-dimensional analytic primitives. Explain the integration bounds, recurrence/primitive definitions, constants, and assembly; separate analytic identities from numerical evaluation.
- Treatment of cancellation, small/large arguments, precision and any guard-bit or batching policy actually used. Do not oversell accuracy beyond verified evidence.
- Segmented auxiliary quadrature, weighting and cutoff; how it controls the long- and short-range parts of the kernel.
- Leading large-t tail correction, derivation and conditions of validity; exact versus lumped projection of the correction, and distinction between cutoff error and spatial/boundary error.
- Reuse of separable numerical factors for Poisson/Helmholtz applications, contraction order, scratch reuse and CPU/GPU parallel application.
- Sources of error: finite source box, basis interpolation, weak projection, auxiliary quadrature/truncation, roundoff and solver convergence. Explain use of analytic accuracy exercises without conflating them with molecular accuracy.

The existing derivations and prior research are the basis; correct stale material rather than wholesale rewrite in a different notation. Derivations should be sufficiently rigorous for researchers evaluating or extending the method. If helpful, use an appendix for detailed intermediate primitive algebra, keeping the main narrative readable. Explain explicitly what is new relative to the old Fortran/DAGE and legacy HKQM representation (three-axis global nodal Galerkin coefficients, weak load and metric projection, numerical integration algorithm, aux grid/tail handling); distinguish mathematical innovations from software/backend engineering. Preserve attribution to earlier published methods and cite actual references with verified bibliographic details, not invented citations.

## 5. Theory III — Applying the numerical machinery to electronic structure and magnetic currents

### 5.1 Schrödinger, SCF and HF

Assume the reader knows the physical equations. Start from the one-electron Hamiltonian and show how the current solver uses the free-space resolvent at a fixed negative shift to update the residual of a trial state or occupied block. Derive the residual update and, briefly, the direct formulation if useful; verify signs, factors, damping and energy offset against implementation. Explain the distinction between physical Ritz energy, exterior binding threshold and numerical shift; avoid stating that each current iteration requires a negative physical Ritz value. Explain metric orthonormalization, occupied projection and small Ritz problem, accessible subspace/seed dependence, convergence criteria and the two supported RHF/DFT solver strategies without exhaustive knob descriptions.

For RHF start from F = h + 2J - K for restricted spatial orbitals. Use correct kinetic-energy sign and operator notation. Explain how Coulomb integrals use projected density and the Poisson operator; how exchange uses projected pair densities, Green applications and multiplication by occupied orbitals; occupation and energy factors; weak products and metric consistency; frozen Fock operator versus iterative evaluation; reuse of unordered pairs for occupied-block action and the distinction from arbitrary trial-state application. Do not claim that all Fock matrix elements are diagonal or that overall SCF cost is linear in electron count. Discuss method-specific scaling only with defined assumptions.

### 5.2 KSDFT

Start from the familiar Kohn–Sham equations, not the Hohenberg–Kohn theorems. Explain construction of total density, its gradient, sigma, Hartree operator and XC energy density at element quadrature points; Libxc supplies semilocal functional derivatives. Derive the weak GGA operator (consistent variation of energy with respect to the orbital/density):
```math
W_{xc}=B^\dagger\operatorname{diag}(wf_\rho)B+
\sum_d[D_d^\dagger\operatorname{diag}(wg_d)B+B^\dagger\operatorname{diag}(wg_d)D_d],
\quad g_d=2 f_\sigma\partial_d\rho,
\quad V_{xc}=M^{-1}W_{xc}.
```
Verify notation and occupation factors; explain how the formulation avoids explicitly computing the strong-form divergence. Describe LDA, GGA and full-range global hybrids as numerical specializations, with exact-exchange fraction and consistent energy accounting. Explain pure GGA skipping exchange integrals, and Libxc's FP64 boundary and derivative/AD policy. Mention why unsupported meta-GGA and range-separated hybrids present different operator/kernel requirements, without proposing new implementations or claiming an intrinsic impossibility.

### 5.3 Nuclear potentials and general Hamiltonians

Explain why the bare nuclear singularity is difficult for the current polynomial representation; document supported regularization models and how the different approaches enter the numerical local operator, including units, signs and sources. Explain how numerical errors of a softened physical model differ from errors of solving the chosen model. Highlight arbitrary external potentials and absence of an AtomsBase requirement for model systems. Point to existing model/benchmark evidence, not extensive new nuclear-potential research.

### 5.4 Magnetic field and current implementation

The audience knows magnetic currents. Focus on the mathematical implementation rather than aromaticity background. Use the agreed general minimal-coupling Hamiltonian with signed charge q:

```math
H[\mathbf A]=\frac{(\mathbf p-q\mathbf A)^2}{2m}+V,
\qquad \mathbf p=-i\hbar\nabla,\qquad q=-e.
```
Use the general noncommuting expansion -q(p·A + A·p)/(2m) + q²A²/(2m) and the correct gauge phase. Explain uniform vector potential A = B × (r - origin)/2, arbitrary analytical or sampled vector potentials including nonzero divergence, and weak magnetic kinetic action with complex coefficients. Verify coefficients and signs against modern tests; do not reuse legacy sign conventions. Show how the field-free resolvent remains applicable to the residual including magnetic terms.

Explain finite-field SCF/eigensolve versus derivative response, fixed-iteration ForwardDiff through updates and metric orthonormalization, treatment of zero-field (or consistent nonzero) reference, and orbital/current/energy tangent extraction. State why converged reference alone is insufficient and how to inspect both primal and tangent residuals, response-iteration convergence and finite-basis/gauge errors. Do not imply this is a separately solved analytically converged coupled-perturbed response method or claim exact differentiation of adaptive stopping.

Explain current expression using signed electron charge, occupation and consistent units; weak projection of paramagnetic and diamagnetic terms; orbital and orbital-group contributions; finite-field versus derivative units; magnetizability and magnetic moments; current continuity and exact-element-face integration. Distinguish gauge-dependent dia/paramagnetic terms from local diatropic/paratropic circulation, and orbital contributions from invariant total current. The local sign split is not a divergence-free decomposition. Explain limitations of plot sampling, VTK interpolation and sign-split flux quadrature. Describe modern toroidal–poloidal decomposition as future work, not an available modern method. Archive legacy instructions if useful rather than document legacy behavior as current.

## 6. Example suite

Provide a small coherent set of self-contained scripts and a short `examples/README.md` explaining purpose, dependencies, invocation from an instantiated Julia environment, expected outputs, default runtime/resource class, and how to increase resolution. Exact filenames are flexible if cross-links and invocations are consistent.

1. **Poisson/Helmholtz Gaussian source:** construct grid and scalar source, apply both kernels, compare with analytic references (use correct source and normalization for each, or existing accuracy functions), optionally visualize; show the usefulness beyond quantum mechanics.
2. **Molecular electronic structure (H2):** AtomsBase molecule, grid generation/manual choice, explicit supported nuclear model, RHF and B3LYP, restart and inspect energies/density/orbital/occupation, optional plot. Keep this small, runnable and clearly label numerical/model accuracy limits. A simple one-particle custom-potential snippet can be included in the docs without another standalone script.
3. **Six-center Gaussian magnetic ring:** flagship, detailed requirements in Section 7.
4. **GPU workflow:** ideally reuses an existing scientific example or model; demonstrate array/backend selection and optional native Libxc configuration with explicit staged alternative. No dependence on test-only helper infrastructure in the public example, no hidden CPU fallback, and no new hardware requirement. Record unavailable native hardware or library tests honestly.

Do not add a separate full magnetic model tutorial or BLYP study. Preserve test/benchmark use of helper functions (e.g. analytic wells, rings including four-center variants and visualization smoke fixture) by moving them to development/test support or retaining appropriate helpers; avoid duplicated scientific code. Public examples should not need test fixture files or internal functions unless there is no public replacement, in which case report the gap. Use comments explaining scientific steps rather than mechanically restating Julia code. Prefer configurable functions with sensible entry points, concise top-level CLI examples, and no costly calculation merely by importing a helper file. Provide command invocations that actually run. Plotting is optional, VTK export selectable. Avoid committing huge field dumps or unnecessary generated files. Keep reasonable small explicit smoke modes as sanity checks, not as the scientific flagship default.

## 7. Flagship: six-center Gaussian potential ring current

### 7.1 Scientific model and motivation

The principal example should demonstrate why HKQM is different: arbitrary external potentials on a numerical basis, no atom-centered orbital basis or explicit nuclear charges needed for this model, restricted SCF, magnetic response, operator-based properties and visualization all in one research workflow. Connect it to the foundations of aromatic ring currents and benzene. Explain that this is a six-electron Gaussian-well model, not an all-electron benzene calculation nor evidence of quantitative benzene agreement. Compare qualitatively where scientifically supported; future quantitative comparisons to literature (particularly work by Dage Sundholm and colleagues) are separate research.

Start with the model used in M7, not an undocumented fit:
- Six centers on a radius of 2.2 bohr in the xy plane at angles 2πk/6.
- Sum of six attractive wells, depth 5 hartree per center, anisotropic Cartesian exponents (0.65, 0.65, 0.85) bohr⁻².
- Six electrons (three doubly occupied spatial orbitals), initially symmetric and angular-harmonic combinations of Gaussian seeds. Zero exterior potential.
- Uniform field perturbation parallel to +z; default center/gauge origin at the ring origin.

Check exact model definitions in `examples/magnetic-models.jl` and previous report. Record full parameters and any justified changes explicitly; don't tune to manufacture desired circulation or claim model equivalence to benzene. M7's exploratory exact 11³ RHF reference gave predominantly diatropic circulation but significant nodal divergence. M8's tiny 5³ driver check was unbound and skipped response. These historical outputs motivate proper grid calculations; they are not final research results.

### 7.2 Calculation and configuration

Make the six-center case the default flagship, not a combined expensive four/six-ring suite. Keep the four-center model for historical/development reproduction if relevant. Offer clear configuration of box, elements, nodes per element, precision, backend, mass metric, auxiliary rule/tail, solver controls, functional, field direction, response iterations and output choices. Use existing public APIs and memory controls; do not develop a new calculation framework. Expose a simple documented invocation and configuration, e.g. a function `magnetic_ring(; nelements=16, npoints=9, ...)` (illustrative; actual names should be straightforward and consistent). Supply optional resume/restart via supported initial-state/result interfaces where useful. Do not require persistent serialization/interpolation infrastructure to be added in M9.

- RHF reference and magnetic response.
- **B3LYP** reference and magnetic response, preferably starting from the converged HF occupied states when appropriate.
- Use existing `:b3lyp` selector (currently Libxc `:hyb_gga_xc_b3lyp`, VWN-RPA variant and 20% full-range exchange; confirm and record actual metadata and library version). Do not silently substitute PBE0 or a different B3LYP variant. Record derivative capabilities required for response.
- Functional selectable; optional `:blyp` (B88 + LYP, no exact exchange) for quicker exploratory DFT/response or optional initial guess through existing restart workflow. No separate BLYP convergence requirement or automated BLYP→B3LYP workflow.
- Need not operate both methods simultaneously; release unneeded large arrays and reuse workspaces as appropriate. Do not retain all 3D currents, SCF states or AD histories across a sweep unnecessarily. Sequential method/field extraction and output are fine. Use public memory estimates but measure actual peak memory for representative runs. Native CPU computation is the default, with GPU optional.
- Require a bound, converged reference before interpreting response. Inspect residual, orbital energies, occupations, metric orthonormality and status. Check primal/tangent residual histories and response-property change with iteration count. Choose appropriate negative shift, damping, tolerances and iteration limits empirically, record them. Do not reuse M7 iteration count blindly. Explicitly label unconverged references/responses and do not use them as the final scientific illustration.

### 7.3 Grid resolution and modest convergence study (required effort, no invented result)

This example should have a **proper numerical grid**. Target approximately 128³ and 256³ unique spatial nodes; e.g. with 16 and 32 eight-degree Lobatto elements per axis, nine local nodes per element, the natural counts are 129³ and 257³. A 65³ or smaller explicit smoke mode is useful during development, not a substitute for the intended scientific demonstration. Prefer an even number of symmetric elements for the central integration face. Different combinations of width and degree may be more effective for smooth Gaussian wells; allow both to be changed. Verify actual unique grid size and physical box. Start from the M7 12-bohr full side length and check orbital decay and at least a practical box-sensitivity check independently of resolution; change it if justified and report.

Use Float64 and exact mass as the primary scientific baseline, with the current auxiliary defaults or an explicitly justified and verified rule and tail policy. Lumped mass, Float32 and coarser auxiliary rules may be compared or used for exploratory workloads, but do not silently use them as the exact reference to fit memory. Report accuracy and physical-model limitations. A 128³/256³ benchmark in M6 used lumped mass, 32 auxiliary points and a smaller electronic system; it does not establish exact-mass six-electron SCF/AD timings. Full grid memory grows cubically; a Float64 field alone occupies 16/128 MiB at exactly 128³/256³, a complex field twice that, and first-order AD adds tangent storage. These are not total memory figures. Avoid unrealistic assumptions from the field-size calculation.

Required work:
1. Run an initial convergence pilot and choose practical settings.
2. Attempt converged RHF and B3LYP references and response on approximately 128³; use them for the tutorial if sufficiently resolved.
3. Attempt refinement to approximately 256³ for both reference and response where resources allow; compare important magnetic properties. If possible choose the best adequately resolved result for publication in the docs rather than blindly favoring the largest grid.
4. Compare the changes in total electronic energy, occupied orbital energies, SCF residual and bound-state status; primal/tangent response diagnostics, integrated ring-current strength, magnetizability, current continuity and spatial topology. Compare the same physical flux face/ranges and units across grids; if comparing field data pointwise, use explicit common sampling and state limitations. Check response-iteration and box sensitivity separately; distinguish discretization error from iteration error. Gauge/origin consistency checks and finite-field comparison on a suitable moderate grid are useful supporting evidence if affordable; retain existing tests regardless.
5. Collect wall-clock time and peak resident memory with clear scope per grid construction, SCF and magnetic response (plot/export separately when useful). Record CPU model, RAM, Julia, threads and BLAS threads, exact commit, libraries, metric, coefficient and kernel precision, resolution and actual quadrature. Do not conflate cumulative Julia allocations or allocator pool usage with peak RSS.
6. Use practical desktop/laptop CPU resource constraints and the memory estimator; do not launch a run that exceeds available RAM or risks destabilizing the host. Measure or estimate before starting the larger case; record why any high-resolution run is stopped or unavailable. If 256³ on available hardware is infeasible, provide a reproducible command/configuration, report the actual largest successful grid and limitations; don't claim it was tested. Likewise if 128³ cannot be completed, document the blocker with measurements and mark the scientific acceptance as pending, not automatically passed. A GPU run may supplement but does not prove CPU practicality.

No strict invented numerical convergence threshold or universal target runtime has been agreed. Choose transparent solver criteria and report numerical differences, residuals and plots so the author can assess whether results are usable. The aim is a representative scientific example with readily accessible computational resources, not full production benzene convergence or an optimization project. If performance or numerical defects block calculation, investigate and report; fix narrowly scoped clear bugs with regression tests, but do not sidetrack into major new algorithms or backend tuning.

### 7.4 Scientific analysis and visualization outputs

Show the complete workflow in the example and tutorial:
- Define model, grid and seed; solve HF or B3LYP and check reference.
- Obtain z-directed magnetic response with result-based interface using recorded settings. Inspect response diagnostics.
- Compute number density, occupied-orbital plots as useful, total current response, individual/group orbital contributions, para/diamagnetic contributions, and signed local diatropic/paratropic circulation. Select contributions via public interfaces; confirm component and occupation sums within appropriate precision. Preserve physical units and response parameter scale.
- Integrate current through a half-plane cutting the ring, e.g. y=0, x from 0 to outer face, z over whole box, normal +y. Use actual element boundaries and physical coordinate ranges and document sign convention. Output net and signed positive/negative flux where useful, in nA/T; don't confuse flux decomposition with azimuthal circulation. Show continuity and moment/magnetizability from the calculated field.
- Create a clear actual calculated current illustration, e.g. 2D in-plane arrows/streamlines with signed circulation color, Gaussian center overlays, physical axes and meaningful legend, and optionally one orbital contribution and comparison of RHF vs B3LYP. Figure captions must state the method/grid/response status and model. Keep visual sampling separate from numerical analysis resolution. Do not portray manufactured ring vectors as a scientific result.
- Demonstrate ParaView export of named compatible density/current fields (and optionally complex states) with binary rectilinear grid and scale metadata, and optional Makie visualization. Select necessary exported fields rather than huge redundant dumps by default. Validate any scientific figure/export for finite values, actual spatial orientations, physical scale and correct label. Keep small reproducible images in docs or README; large numerical data may stay in local output and regenerated via instructions.

The tutorial should be approachable despite underlying computation time. Provide a smoke/quick mode and a clearly documented science-quality configuration, estimated/measured runtime and RAM where known. Use measured output in tutorials; not fabricated values or excessively precise unconverged figures.

## 8. Validation, reproducibility and handoff

- Establish baseline tests on current checkout, run migrated full default CPU test suite, run affected targeted tests after edits. Preserve numerical/core behavior except clearly justified fixes. Do not load Makie in the base path.
- Run all primary CPU examples with documented smoke/default settings where practical. Run representative converged molecular example and flagship numerical cases of Section 7 as separate opt-in runs. Record exact invocations, settings, termination states, results, hardware and measured resource usage. Do not add long-running high-resolution cases to routine CI or Documenter.
- Validate a real current plot (supported headless backend is fine), VTK data and scale using existing independent validator approach as applicable. Distinguish reader/filter tests from actual GUI tests; if unavailable note missing coverage. GPU example: exercise if hardware and native/staged libraries available; otherwise verify configuration and clearly report unexecuted cases. Don't claim a successful GPU run based on CPU-only testing.
- Build Documenter manual with actual environment. Check warnings, link targets, math rendering, example snippets, navigation and images. Confirm no stale published milestone pages, legacy API tutorials or obsolete backends. Verify README relative figure links and published paths. Update references to moved reports and instructions in tests/benchmarks/docs. Ensure previously executable historical commands still have a path to their fixtures.
- Write a separate `development/reports/milestone9-results.md` (or agreed report directory) with commit IDs, change summary, validation commands and assertion counts, examples/plot check, ring model/configurations, numerical results and convergence differences, resource measurements, unavailable tests, limitations and recommendations. Separate measured data from estimates. Report cases by method, grid and response status, not merely “passed”. Keep compact raw tabular data and scripts for re-running high-resolution comparisons under benchmark or development output; avoid huge binary artifacts in Git. Preserve M1–8 reports, raw measurements and limitations.
- Final summary should identify science-quality default vs smoke configuration and whether 128³ and 256³ targets actually completed. List unresolved failures rather than silently lowering acceptance.

### Acceptance checklist

- [ ] Short tutorial-oriented published documentation, appropriate for experienced computational/theoretical chemists.
- [ ] Rigorous modern Green's-function, Galerkin and integration theory derived from actual implementation; mathematical signs, factors, units and conventions audited, attribution and citations verified.
- [ ] HF, KSDFT and magnetic theory explain application of this machinery (not basic chemistry textbook material).
- [ ] Historical milestone reports and plans preserved outside public manual; links and benchmark reproduction retained.
- [ ] Small self-contained public examples and README, modern API and optional plotting, no unnecessary test dependencies.
- [ ] Flagship six-center ring with actual converged reference/response when achievable; B3LYP primary DFT, RHF comparison, optional BLYP.
- [ ] Approximately 128³ science target and 256³ refinement attempted within available CPU resources; clearly reported numerical accuracy, response convergence, memory, runtimes and remaining limitations.
- [ ] Actual calculated ring figure and integrated current output documented if a sufficiently converged result is obtained; no fabricated or manufactured result presented as scientific.
- [ ] Full regression suite and docs build checked, examples and export validated; hardware-dependent gaps clearly stated.
- [ ] M9 development report and reproduction commands completed.

### Out of scope

Exhaustive API and developer manuals, final v0.3 API/legacy source retirement and release checklist, substantial new algorithms or optimizations, new initial-state or SCF methods, new nuclear potential research, meta-GGA/range-separated hybrids or ML functionals, new toroidal–poloidal decomposition, arbitrary flux integration surfaces, automated BLYP initialization pipeline, broad functional benchmarking, definitive Gaussian-ring/benzene comparisons, full production basis-convergence study and completing the scientific article. Keep notes on promising follow-up investigations for later milestones.

The success criterion is that a researcher can understand the distinctive numerical method, follow a concise tutorial, run the real six-center magnetic-current example, and extend these techniques to their own research systems.
