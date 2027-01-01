# HKQM.jl — Milestone 7: magnetic fields, magnetic response and current densities

## 1. Objective and starting point

Implement the basic magnetic-field and magnetic-current capabilities of the new HKQM numerical electronic-structure framework. The two main calculation modes are self-consistent calculations in finite external magnetic fields and automatic differentiation (AD) of the electronic solution with respect to magnetic perturbations, particularly the zero-field magnetic response. Preserve the distinctive ability of HKQM to use general externally supplied vector potentials, not just uniform magnetic fields or angular momentum coupling.

The principal scientific deliverables are reliable magnetic currents and their response fields. Basic analysis and visualization are required, but sophisticated current integration, current topology, the future GIMIC rewrite, and production-quality visualization are not. Toroidal–poloidal decomposition is explicitly exploratory and must not delay the required deliverables.

Repository: https://github.com/tjjarvinen/HKQM.jl

Milestone 6 was merged as PR #136, commit af6dbafefbade742af2d60b7758f7f898ca43b19 (Support GPU calculations). Start from the actual current merged master, including newer commits if present; honor the maintainer's requested branch. Inspect AGENTS.md, Git status, dependencies, tests, CI and documentation first. Do not merge to master or remove unrelated work.

Inspect at least:

- src/submodules/HelmholtzKernel/: analytical Gaussian kernel factors, finite elements, metric and projection operators, differentiation, device storage and Green workspaces.
- src/submodules/QuantumSystem/: operators.jl, galerkin-operators.jl, solvers.jl, restricted-hf.jl, rhf-solver.jl, electronic_structure.jl, quantum_states.jl, xc-functional.jl, xc-galerkin.jl, xc-library.jl, isolated-systems.jl and relevant supporting files.
- Existing HamiltonOperatorMagneticField, vector_potential, momentum_operator, older magnetic_current and para_magnetic_current routines, and examples/magnetic_currents*.jl. These predate the modern solver and Galerkin paths and should not be assumed correct or compatible.
- src/submodules/ToroidalCurrent.jl and docs/src/toroidal-poloidal.md for historical context only. The legacy decomposition is known to have problems. Do not build the new decomposition by modifying or routing through it.
- Earlier milestone instructions/results and examples, especially docs/src/milestone6-results.md, docs/src/gpu-electronic-structure.md, and the M6 CPU and opt-in GPU tests.
- Existing visualization example and package extensions. The old visualization example assumes six-dimensional legacy storage; use the actual new nodal representation.

Record the baseline default CPU tests and available GPU test environment before implementation. M6 reported 1,055 passing default CPU assertions and 271 GPU assertions each with native and staged XC on AMD. These are historical figures, not a substitute for checking the actual checkout. NVIDIA hardware validation was pending; retain the selectable CUDA test route. M6 identified a large-grid FP32 overlap-reduction issue and performance/memory questions; do not make resolving those unrelated optimization issues part of M7.

## 2. Scope and priorities

### Required

1. General vector-potential magnetic Hamiltonian in the new numerical framework, with uniform field and gauge-origin convenience functions.
2. Finite-field single-particle Schrödinger, spin-restricted closed-shell HF, LDA/GGA and global hybrid DFT calculations.
3. First-order ForwardDiff through a prescribed number of iterations starting from a converged reference electronic structure, including zero-field current response, directional derivatives and full Cartesian field-response tensor. Allow general vector-potential parameter derivatives at a selected reference point.
4. Total, paramagnetic, diamagnetic and individual occupied-orbital current contributions for finite-field and response results; grid-aware fields, divergence/continuity diagnostics, orbital magnetic moment and magnetizability.
5. Basic integration of currents on grid-aligned element surfaces and basic local diatropic/paratropic visualization/analysis. Do not turn these into surface-design or current topology projects.
6. Simple Makie visualizations and selectable rectilinear VTK export for ParaView; test that they work.
7. Preserve CPU/GPU capability, both mass metrics and existing precision/AD functionality; validate the core magnetic workflow on available hardware.
8. Tests, numerical benchmarks, examples, concise documentation and a milestone results report.

### Exploratory only (after the required work)

- General-purpose two-dimensional logarithmic Poisson solver based on the existing separable Green's-function infrastructure.
- Completely new Cartesian toroidal–poloidal decomposition. Try only while the necessary mathematical and numerical steps remain tractable. Report problems and stop this optional work if simple solutions are not available. Partial independently validated numerical improvements may be retained. No M7 acceptance criterion depends on completing this work.

### Out of scope

- Spin Zeeman terms, open-shell/spin-polarized SCF, spin–orbit and relativistic physics, self-consistent electromagnetic fields, extreme-field physical modelling, current-dependent XC functionals (CDFT), meta-GGA, range-separated hybrids and new pseudopotentials.
- Full implicit differentiation or a dedicated coupled-perturbed response solver, reverse-mode AD through converged SCF, mandatory nested magnetic-response AD, differentiation of canonical eigensolvers or all solver control.
- Selective CPU/GPU Green offload, new stable memory policy, multi-GPU and further M6 optimization work.
- Cubes–bubbles implementation; possible angular momentum restrictions of spherical bubbles must NOT be imposed on Cartesian vector-potential calculations.
- Arbitrary surface setup GUI, adaptive current-flux integration, advanced streamline/topology tools, publication-quality rendering, external electronic structure density-matrix interfaces, GIAO processing or GIMIC feature parity.
- Legacy removal, major API cleanup and complete documentation overhaul (planned M8).

## 3. Architectural principles

The maintainer is part of the GIMIC development team and has discussed and received approval for a future rewrite using HKQM as its numerical foundation. This informs M7's design but is not a deliverable of M7.

- Retain the separation between HelmholtzKernel (general numerical fields/operators) and QuantumSystem (electronic structure/current generation). Generality should follow the mathematics; use specialized quantum operations naturally where appropriate.
- Separate current generation from analysis, plotting and export. A current field constructed from arbitrary compatible numerical data must be usable by analysis without providing a Hamiltonian, occupied states or SCF result. Preserve units, coordinates, grid association and component ordering. Do not design external program import formats or a large new abstraction hierarchy yet.
- Use the existing arrays, grid metrics, element quadrature and reusable workspaces. Avoid full global dense matrices, repeated invariant kernel construction, unnecessary full-field copies, and storing all orbital current or response components when not requested.
- Keep GPU implementation vendor independent, following M6: generic Julia array operations, existing BLAS and KernelAbstractions kernels; no new mandatory CUDA/AMDGPU dependencies or vendor APIs in the new numerical code. Vendor diagnostics and backend imports in opt-in tests/examples are fine. Keep fields device resident throughout calculation except explicit host diagnostics/visualization or selected XC staging.
- Preserve the existing public CPU defaults and supported calls. The interfaces illustrated below are not mandatory final spellings. Favor small composable functions and follow actual package conventions. Keep experimental interfaces revisable.
- Leave legacy routines intact for M8. Update or add modern examples, not by masking the new implementation behind old physical solvers.

## 4. General vector-potential Hamiltonian

### 4.1 Conventions and mathematical operator

Use physical charge q and canonical momentum p = -iℏ∇:

$$
H[\mathbf A] = \frac{(\mathbf p-q\mathbf A)^2}{2m}+V.
$$

For an electron in atomic units (q = -1, m = ℏ = 1),

$$
H = -\frac12\nabla^2
+\frac12(\mathbf p\cdot\mathbf A+\mathbf A\cdot\mathbf p)
+\frac12|\mathbf A|^2+V
= -\frac12\nabla^2-i\mathbf A\cdot\nabla-\frac{i}{2}\nabla\cdot\mathbf A+\frac12|\mathbf A|^2+V.
$$

Check the existing UnitfulAtomic conventions and legacy signs; the old code uses an opposite vector-potential sign together with another minimal-coupling convention. Establish a consistent convention across Hamiltonian, current, magnetic moment, gauge transformation and documented units. Do not silently mix old and new signs. For physical SI charge q, the vector potential has units T·m, and the kinetic momentum is p-qA. Under A → A + ∇χ the wavefunction transforms ψ → exp(i q χ/ℏ)ψ.

The uniform field convenience construction is

$$
\mathbf A(\mathbf r)=\tfrac12\mathbf B\times(\mathbf r-\mathbf r_0).
$$

This is just one possible vector potential; do not replace the implementation by L·B coupling, assume ∇·A = 0, or require spherical symmetry. Arbitrary smooth real spatially varying/numerically represented A must be allowed, including gauges with nonzero divergence. Magnetic fields are external; do not add a Maxwell self-consistency problem. Uniform-field angular momentum formula H_linear = B·L/2 in electronic atomic units may be used for independent tests.

Separate the ordinary free Laplacian from the rest of the Hamiltonian as before. Treat all magnetic terms as effective source/operator contributions; reuse the existing field-free Helmholtz resolvent, metric, shift convention and boundary treatment. Do not create a magnetic Green's function or shift an energy/potential inconsistently. For confining model potentials or finite fields, document how reference offsets, exterior/binding checks and finite-box boundary effects are treated; do not infer an unbound state from an invalid field-free threshold.

### 4.2 Galerkin implementation

Prefer the symmetric weak form for the linear magnetic term. For electrons in atomic units, with compatible boundary conditions,

$$
\langle u|H_{\rm lin}|v\rangle
=\frac12\{\langle \mathbf p u|\mathbf A v\rangle+\langle \mathbf A u|\mathbf p v\rangle\}.
$$

Use consistent element quadrature and projection, complex conjugation, shared-node assembly and the active exact/lumped mass metric. A weak representation of A² is also needed. Numerical adjoints must be tested in the physical mass metric; do not simply assume nodal multiplication or a derivative matrix is Hermitian. Investigate the expanded differential form as an independent check where differentiable A is available, not as a requirement to differentiate arbitrary supplied vector fields. Report boundary assumptions and quadrature effects, especially on nonuniform elements.

Accept at least a callable analytical vector potential (with user parameters) and three grid-resolved component fields; support uniform B and gauge-origin helper. Follow the established coordinate/unit conventions; convert/prepare appropriate numeric arrays and user parameters without placing unsupported host callables in GPU kernels. Preserve AD dependence in field construction, including zero primal fields with nonzero tangents. Use explicit error checks for unsupported grids, units and vector potentials. Do not lose imaginary or dual parts through real/Float64 conversion, premature zero-field special cases or cached data.

### 4.3 Solver integration

Integrate the magnetic action into the modern eigensolve and restricted HF/DFT pathways and energy decomposition. Inspect special-case dispatch on HamiltonOperator, the optimized one-electron action, the external LocalPotential checks, effective source construction, occupied Fock action, and initial-state type promotion. The old HamiltonOperatorMagneticField callable alone does not integrate with these paths. Keep the existing no-field optimized path when appropriate but share magnetic operations across solvers and fixed-state energy/current analysis.

- Promote real initial orbitals to an appropriate complex type even when the input vector potential has zero value but may carry tangents. Preserve unit conventions and prepare invariant fields once.
- Allow a converged no-field solution as initial guess; permit user-supplied initial states and the existing initialization route where applicable. Small magnetic perturbations should normally converge quickly but report actual convergence. No new initialization research.
- Preserve both existing RHF strategies for finite field where feasible; any remaining unsupported solver strategy must be explicit, not silently redirected. The differentiated iteration described below targets the orbital-residual strategy as baseline, not nested diagonalization.
- Include magnetic one-electron contributions in total energies, fixed-state energy derivatives and Fock consistency/diagnostics. Test Hermiticity, reality of energies, orthonormality and occupied exchange conjugation. Preserve CPU and GPU exchange and XC machinery from M6. Standard LDA/GGA/hybrid functionals depend on density/sigma as in M5–6; clarify that this is not full current-density functional theory.
- Treat ordinary finite-field SCF controls as before; no numerical tolerance weakening to force example convergence.

## 5. Automatic differentiation of the SCF solution

### 5.1 Agreed workflow

1. Perform a normal converged calculation without vector potential.
2. Start a conventional complex calculation with the desired reference vector potential from that solution; converge it. At zero field a redundant complex SCF may be omitted if the zero-value magnetic Hamiltonian is equivalent and the correctly promoted reference satisfies the magnetic solver residual. For nonzero reference fields actually converge the perturbed calculation before AD.
3. Treat converged reference orbitals as constant initial coefficients and seed the independent vector-potential parameters with ForwardDiff. Run a fixed, user-selectable number of differentiated iterations starting at the reference. The primal parameter value stays at the chosen reference (exactly zero B for zero-field response). Do NOT approximate zero-field response by differentiating at a small nonzero field.
4. Extract primal/tangent states, energies and current properties. Evaluate and report derivative convergence independently of ordinary energy convergence.

If an SCF iteration is Ψ_{n+1}=G(Ψ_n,λ), its tangent iteration is

$$
\Psi'_{n+1}=G_\Psi\Psi'_n+G_\lambda,\qquad \Psi'_0=0.
$$

When convergent, this approaches the differentiated self-consistent fixed point. Do not claim finite unrolling automatically gives an exact derivative; the number of steps and tolerance of the reference calculation matter, and degeneracies or an unstable response iteration can prevent convergence.

### 5.2 Implementation strategy

Factor or reuse the ordinary orbital-residual update in a form which supports a fixed number of iterations with complex dual-valued coefficients, including the Fock/density/exchange/XC action, Helmholtz preconditioner, orbital update and metric orthonormalization. Preserve/adapt M6 ForwardDiff support for fixed-state operators and general numerical kernels. Do not replace these actions with finite differences to obtain the response. A separate implicit response solver is not required.

Inspect concrete scalar-type restrictions, allocations, primal-only branching, BLAS dispatch, thresholds, overlap/orthogonality checks and final canonical rotation in rhf-solver.jl and solvers.jl. Keep shift, damping and iteration count fixed in the differentiated stage (or explicitly freeze any needed primal choices); use a fixed negative resolvent shift compatible with the reference. Do not differentiate SVD-based subspace diagnostics, eigenvalue sorting, convergence break conditions, final canonicalization or other control flow merely to expose the physical response. Avoid new solver duplication; use the residual update and metric normalization with type-generic operations. Where needed evaluate diagnostics on primal values outside the differentiated action.

Require tangent orthonormality: for occupied coefficient block Ψ and metric M, Ψ†MΨ=I implies Ψ'†MΨ+Ψ†MΨ'=0. Arbitrary phase/occupied rotations should not be mistaken for physical response; avoid repeated canonical rotations during AD and compare physical quantities or gauge-aligned subspaces. Handle/report ambiguous degenerate occupations, rank loss and nonconvergent tangents honestly. Use independent reference data and avoid mutating the caller's converged state unexpectedly.

Preserve device residency for supported dual/complex arithmetic; use portable M6 coefficient paths as needed. Respect XC library derivative availability and explicit native/staged modes. For conventional LDA/GGA/hybrid first-order response use the additional XC derivatives when required; do not manufacture unsupported derivative values. Initial GPU support/validation should use representative converged cases and FP64; test FP32 as reasonable, record actual limitations without undertaking unrelated M6 optimization.

A smooth time-reversal-symmetric closed-shell zero-field branch permits real zero-field orbitals and primarily imaginary first-order tangents (up to occupied gauge); total density and ordinary semilocal XC/Hartree density responses vanish to first order. Exact exchange generally still has an operator response. Use these as validation properties, not as assumptions restricting the general vector-potential implementation or skipping required terms (especially at nonzero reference fields).

### 5.3 Parameters and result interface

- Accept a field-direction derivative and full Cartesian susceptibility. For a parameterized A(r;λ), support differentiation with respect to clearly defined real parameters at the reference; this is the general interface, not a separate feature limited to uniform B. Physical units and scaling of derivatives must be explicit.
- For Cartesian response define J_{αβ} = ∂j_α/∂B_β. Store/return ordered directions or allow sequential calculations to control memory; do not require all three direction scratch allocations at once. Test direction contractions against direct directional AD.
- Provide selectable fixed AD iteration counts, diagnostics and status. An illustration is magnetic_response(result; iterations=20, direction=...), with actual names adapted to the package. At zero field do not ask for a direction inferred from a zero magnetic field vector; use the requested perturbation direction, or calculate the three Cartesian components.
- Keep the primal and tangent state types and reference metadata available for subsequent current and property analysis.
- Initially do not freeze a universal automatic response-convergence threshold. Investigate counts e.g. 5, 10, 20, 40, 80 (adjust for actual convergence), changes in orbital derivative norms, differentiated residual, physical current susceptibility, flux and magnetic moment/magnetizability. Report these as functions of iteration count. A fixed number of iterations alone is not proof of convergence; energy or primal variation vanishing alone is particularly insufficient at zero field.
- Compare to central finite differences using several field strengths, same grids, physical branch, energy conventions and tight primal tolerances; phase-align orbitals or compare invariant quantities. Finite differences are validation, not the production magnetic response algorithm.

## 6. Current density representation, components and properties

### 6.1 Current density

For electronic charge current in atomic units (no spin current), with occupied spatial orbitals ψ_i and occupation f_i (2 for restricted closed shell, 1 for single-electron Schrödinger),

$$
\rho=\sum_i f_i|\psi_i|^2,
\quad \mathbf j_{\rm p}=-\sum_i f_i\operatorname{Im}(\psi_i^*\nabla\psi_i),
\quad \mathbf j_{\rm d}=-\rho\mathbf A,
\quad \mathbf j=\mathbf j_{\rm p}+\mathbf j_{\rm d}.
$$

For general q, m and ℏ the charge current contributions are (qℏ/m)Σ f_i Im(ψ_i*∇ψ_i) and -(q²/m)ρA. Distinguish charge current from probability/particle current and label units. Use consistent Hamiltonian conventions. Provide total, paramagnetic, diamagnetic and selected individual orbital contributions for both finite field and response. Compute orbital fields on request rather than retaining all orbital fields by default. Allow combination of response tensor columns, and distinguish unscaled susceptibility (e.g. current density/T) from the current produced by a supplied physical field.

At zero uniform field the diamagnetic susceptibility provides an independent analytical test:

$$
\frac{\partial\mathbf j_{\rm d}}{\partial B_\beta}\bigg|_0
=-\frac12\rho_0\,\mathbf e_\beta\times(\mathbf r-\mathbf r_0).
$$

For general reference A include both density and explicit A tangents, without assuming the density derivative is zero. Use AD on the same current implementation where appropriate. Test that total equals the sum of components and of occupied contributions. Individual orbital quantities depend on the occupied representation and individual para/dia quantities on gauge; do not advertise them as invariant. Total physical current should become gauge independent with numerical convergence. Compare gauge-related wavefunctions, total fields and energies for multiple origins/gauges rather than expecting exact finite-basis invariance.

Use supported nodal derivatives and/or element quadrature evaluations of wavefunctions/derivatives; investigate how representation and projection affect continuity and accuracy, especially shared element boundaries. Return usable grid-aware vector fields, with clear coordinate/component ordering; provide generic field construction from numerical data for later use by non-HKQM current generators. Do not overload electronic QuantumState semantics unnecessarily if a generic field representation is better suited.

### 6.2 Analysis

- Provide current divergence and continuity diagnostics (e.g. norm and optionally spatial field). A stationary localized physical current in this closed-shell self-consistent framework should be divergence-free in the continuous theory; numerical errors, nonlocal exchange contributions for individual orbitals, and finite boundaries must be considered. Do NOT impose zero divergence for individual orbital or para/dia parts. Do not hide current errors by silently projecting them away.
- Orbital magnetic moment: m = (1/2)∫ r × j d³r, with consistent origin, units and finite-box considerations. Magnetizability response ξ_{αβ}=∂m_α/∂B_β at zero field; compare with -∂²E/(∂B_α∂B_β) from finite-field energy curvature when practical, consistent charge-current signs and field units. No mandatory second-order AD of complete SCF. Provide the full tensor or directional response where available.
- Distinguish gauge-dependent paramagnetic/diamagnetic contributions from paratropic/diatropic circulation. Basic visual classification: for a selected centre and axis e, define azimuthal unit vector e_φ around that axis, evaluate signed j·e_φ and colour/filter according to its direction relative to the field (or selected perturbation and explicit convention). Handle the axis where e_φ is undefined and document sign conventions. This is a local circulation diagnostic, not a rigorous identification of general closed current pathways or a new topological decomposition. Expose signed quantities rather than falsely interpreting all positive/negative currents as physically distinct mechanisms.
- Keep current-field and analysis APIs independent of how the field was generated. General gradient, divergence, curl, integration and interpolation belong at their natural numerical level.

### 6.3 Basic surface flux (limited scope)

Implement a simple axis-aligned rectangular union of native element faces; a surface is specified using the existing grid geometry (one face or aligned region). For normal e_x, for example,

$$
I=\int_S \mathbf j\cdot\mathbf n\,dS=\int j_x(x_0,y,z)\,dy\,dz.
$$

Use native tensor-product face quadrature / integration weights with no double counting of shared endpoints, consistent projected nodal current or well-defined trace evaluation. Handle face normal/sign, selected region, current component and field/response units. Provide total signed flux and optionally component flux; susceptibility integrals can be expressed in nA/T with explicit conversions. Validate on a manufactured vector field with known surface flux. Coarse numerical integration is acceptable for M7; no requirement for accurate molecular ring-strength benchmarks.

Do not force a new calculation with a specially oriented grid merely to support arbitrary surface choices, silently snap user-defined arbitrary surfaces to nearby faces, or implement an arbitrary-surface GUI. Later interpolation/evaluation at arbitrary quadrature points, adaptive surface integration and interactive plane setup belong in the future GIMIC rewrite.

## 7. Visualization and data exchange

Keep numerical current generation independent of visualization libraries. Use optional dependencies/package extensions or examples as appropriate so ordinary noninteractive CPU/GPU calculations and tests require no graphical installation.

### Makie

Provide small functions for current vectors and streamlines (or appropriate simple alternative when a selected backend cannot provide them), on selected 2D Cartesian planes and basic 3D vector views. Optional magnitude/component heatmaps or nuclear centre overlays are useful if easy. Allow current-field selection through independent analysis: total, individual orbital, para/dia, and local signed diatropic/paratropic visualization; include toroidal/poloidal fields only if available. Select a response direction or visualize a supplied response column. Return Makie objects for customization. Use explicit interpolation/decimation and distinguish visualization sampling from numerical integration. Respect arbitrary nonuniform coordinate ranges and vector orientation; never reuse old six-dimensional assumptions. Move necessary fields to host only for actual plotting/export.

### ParaView

Use WriteVTK.jl or equivalent straightforward optional export of native rectilinear Cartesian coordinates, including nonuniform grids (.vtr), not a forced uniform reinterpolation. Select arbitrary requested fields and export compatible multiple scalars/vectors in the same file. Examples: density, current_total, current_paramagnetic, current_diamagnetic, selected orbital contributions, magnitude, divergence, signed azimuthal component, response_Bx/By/Bz, optional toroidal/poloidal. Export nuclear centre geometry as useful (separate compatible dataset if necessary). Provide metadata (units, coordinate system, gauge origin/reference field, perturbation direction/scale, method, component order) in VTK field data or a simple companion metadata file. Avoid accidentally exporting all orbital fields or losing units/component order.

Provide a reproducible Makie example that actually produces a figure and a ParaView example with VTK file export and basic viewing instructions. Verify coordinates, sizes, layout and vector orientation using actual data; inspect a representative rendered plot and open/visualize the export in ParaView if available. If no GUI/ParaView is available, provide independent VTK read/validation and record that GUI inspection remains pending rather than claiming it occurred. No interactive surface-definition GUI, publication-quality presentation, custom ParaView plugin or automated complete rendering pipeline is required.

## 8. OPTIONAL: new toroidal–poloidal decomposition and 2D Poisson kernel

Only attempt this after the primary magnetic calculations, response, analysis and visualization are established. The old ToroidalCurrent code has issues (z-hardcoded source terms, incorrect handling of arbitrary directions and response contraction, dense 2D regularized log tensor, legacy representation, incorrect units and other bugs). Write new code using the modern framework; leave old code for M8. Do not spend extended research time trying to fix the old implementation.

### 8.1 Cartesian formulation

For a smooth solenoidal field J and a chosen constant unit direction e, use

$$
\mathbf J_{\rm tor}=\nabla\times(\psi\mathbf e),
\qquad \mathbf J_{\rm pol}=\nabla\times\nabla\times(\phi\mathbf e).
$$

Define ∂_∥=e·∇ and ∆_⊥=∆-(e·∇)². Scalar potentials satisfy

$$
-\Delta_\perp\psi=\mathbf e\cdot(\nabla\times\mathbf J),
\qquad -\Delta_\perp\phi=\mathbf e\cdot\mathbf J.
$$

For e=e_z, ∆_⊥=∂_x²+∂_y², J_tor=(∂_yψ,-∂_xψ,0), and J_pol=(∂_x∂_zφ,∂_y∂_zφ,-∆_⊥φ). Solve on transverse slices. Reconstruction requires compatible boundary conditions and treatment of transverse harmonic/zero modes; state the domain and assumptions explicitly. Do not assert exact reconstruction for arbitrary fields on arbitrary bounded domains. For localized solenoidal currents on the full transverse plane, use natural decay/free-space conventions and check truncation and compatibility.

Provide a centre point (default origin) and decomposition direction (default physical magnetic field direction, or selected perturbation direction for response). Normalize and check direction; no inference from a zero field. Keep decomposition direction independent of field direction. The chosen centre defines coordinate origin, analysis domain and potential rotated grid; translation alone does not intrinsically change the fixed-direction Cartesian decomposition on an equivalent domain. Do not confuse this with the distinct centre-dependent spherical decomposition using r-r0. Neither spherical decomposition nor arbitrary molecular topology is needed here.

Work initially with grid-axis-aligned directions and appropriate coordinate permutations for x/y/z. If straightforward, allow arbitrary directions using rotation/resampling of field and grid including vector components; account for bounds, interpolation error and back-transformation. Otherwise report axis-aligned limitation and stop expanding this optional feature. In response calculations first contract the susceptibility tensor with the chosen perturbation vector or select the requested derivative column; then decompose that physical vector field. Do not multiply unrelated component vectors elementwise.

A numerical current can have nonzero divergence. Report it and relative reconstruction residual. If useful, offer an explicit optional longitudinal correction χ solving ∆χ=∇·J with the existing 3D Poisson machinery and consistent sign/normalization, decomposing J-∇χ. Separate and report the removed gradient field and residual; never silently clean an invalid input or assume the para/dia/orbital current is independently solenoidal.

### 8.2 General-purpose 2D Green solver experiment

The preferred new numerical work is to investigate using the existing high-precision separable Gaussian finite-element machinery, not a dense 2D tensor with an arbitrary epsilon singularity regulator. For the positive operator -∆_⊥ the free-space kernel is

$$
G_2(r_\perp)=-\frac{1}{2\pi}\log(r_\perp/L).
$$

A useful Gaussian representation for r>0 is

$$
-\log(r/L)=\int_0^\infty \frac{e^{-t^2r^2}-e^{-t^2L^2}}{t}\,dt.
$$

The first exponential separates into x and y distance factors; the reference subtraction is spatially constant and fixes an arbitrary additive potential convention. Establish compatibility/choice of L and treatment of additive slice-dependent constants, which should not affect the reconstructed curls. The 1/t weight, small-t cancellation, large-t/log singularity, and different dimensional scaling require fresh accuracy work; do not copy the M1 3D Poisson quadrature, normalization or tail correction without derivation and tests. Integrated singularities are not to be hidden by choosing arbitrary epsilon. Use invariant 1D analytic integration factors as appropriate, CPU high-precision setup, active metric and reusable separable contractions across the slices. Do not form large dense global inverse matrices. Keep any generic 2D Poisson solver in HelmholtzKernel, independent of quantum mechanics.

CPU prototype sufficient; benefit from existing backend-independent implementation as natural, not a separate GPU optimization project. A simple independent 2D finite-element reference solve is useful if readily available but not a requirement to develop a second production method.

### 8.3 Staged validation and stopping rules

1. Investigate kernel mathematics and accuracy of Gaussian 2D integration. Validate against analytic/manufactured Poisson source/potential pairs, accounting for constants, boundaries and derivatives.
2. Only if the solver is satisfactory, implement decomposition and test manufactured ψ, φ, their known curls/double curls, and superposed fields. Quantify reconstruction, divergence, recovered components, direction conventions and effects of grid/box size. A centered isotropic harmonic oscillator under a uniform field is a useful purely toroidal benchmark relative to its field axis.
3. Only if those work, try currents from Gaussian ring systems and export components.
4. If kernel quadrature, singularity treatment, boundary conditions, reconstruction or rotation/interpolation poses a significant unresolved numerical issue, try simple fixes only. Stop the optional branch if not straightforward. Report exact problem, tests, accuracy/performance, any partially validated numerical work and recommended future investigation. Retain independently useful validated work, not incorrect functionality advertised as finished. Do not obscure failure or block required M7 completion. No mandate to solve decomposition research now.

## 9. Validation strategy and benchmark systems

Do not use realistic molecules as required tests or require comparisons to GIMIC in this first implementation. Use analytical models, manufactured fields and approximate Gaussian nuclear potentials. Quantify the obtainable accuracy and limitations, not an arbitrary target physical result from an unrelated basis. Keep tests reproducible and reasonably small; larger grid/iteration sweeps and demonstrations can be opt-in benchmarks.

### 9.1 Single-electron analytical harmonic wells (required)

Use isotropic and anisotropic harmonic potential wells to validate the Schrödinger solver before electron interactions, including finite B and AD response. In electronic atomic units with V=ω²r²/2, symmetric gauge centred at the oscillator, B along z, the ground-state reference is

$$
E_0(B)=\sqrt{\omega^2+B^2/4}+\omega/2.
$$

For the wavefunction/density, the transverse oscillator frequency is Ω=√(ω²+B²/4), while the axial frequency is ω. Ground-state orbital is real in its centred gauge and has no paramagnetic current there; physical current is the analytically known -ρA with single occupation. The zero-field orbital derivative is zero in this gauge for the nondegenerate s-like ground state; diamagnetic susceptibility is analytical and orbital magnetizability matches the energy curvature. A displaced gauge or another gauge yields a phase and compensating component currents. If solver requires a negative binding/reference energy for this confining model, add a documented constant offset to the Hamiltonian and analytical reference consistently; do not mistake an offset for a physical effect. Use sufficiently large boxes/resolution and check boundary error.

An anisotropic oscillator with ω_x≠ω_y and field along z has nontrivial paramagnetic orbital response. Use an independent analytical normal-mode reference for energy (or small independent high-accuracy calculation with transparent conventions if necessary), and central finite differences to validate response. Avoid accidental degeneracy. Include physically equivalent vector potentials/gauges (symmetric, displaced, Landau and a smooth gauge with ∇·A≠0), pure-gauge A=∇χ with zero B, and at least one smooth nonuniform-field/general parameterized-vector-potential test. For pure-gauge current-free ground state, check cancellation of para/dia currents and gauge-invariant physical results as the discretization improves.

### 9.2 Gaussian nuclear-potential models

Use the existing approximate Gaussian nuclear potential(s) or documented Gaussian well models as appropriate; distinguish a Gaussian charge/nuclear attraction from a simple Gaussian attractive well and record precise form, parameters, charges, units and model geometry. Do not insist on chemically realistic molecular electron counts/geometries.

- One-centre, one-electron Gaussian potential: magnetic bound-state solver.
- One-centre, two-electron Gaussian potential: converged HF and DFT finite field and response, CPU/GPU.
- Anisotropic / two-centre Gaussian potential, two electrons: nontrivial response, orientation, gauge and multiple centres. Use converging representative small cases.
- Hexagonal six-centre ring in a plane, six electrons (three doubly occupied spatial orbitals): aromatic-like ring-current model.
- Four-centre ring with four electrons (two doubly occupied spatial orbitals), initially slightly rectangular to lift the ambiguous square frontier occupation: antiaromatic-like model. Try the precisely square case as an exploratory degeneracy/nonconvergence study, not a strict successful-SCF criterion.

Use the ring models as the main demonstrations of magnetic currents, orbital contributions and visualization. Tune geometry/potential parameters transparently to obtain useful ring-like states rather than assume electron count alone proves aromaticity/antiaromaticity. Expected diatropic/paratropic tendencies are hypotheses; record actual physical response and limitations (e.g. weak coupling, symmetry or degeneracy, local circulation). No forced result, unsupported claim of realistic molecular accuracy or arbitrary target ring current. If a ring does not converge physically, provide settings, diagnostics and the smaller successful validations; don't make unrelated initialization/solver research a blocker. A small multi-occupied converged model useful for testing exchange and occupied-space rotations should be included.

### 9.3 Test matrix (representative coverage, not exhaustive Cartesian product)

| Area | Required checks / comparisons |
|---|---|
| Regression | Baseline default CPU suite, existing M1–6 functionality, no-field recovery; run available M6 GPU regressions |
| Magnetic operator | Independent analytical or expanded operator references, active-metric Hermiticity, exact/lumped metrics, nonuniform elements, real A including ∇·A≠0, complex coefficients and appropriate boundary conditions |
| Finite field | Converged Schrödinger, RHF and LDA/GGA/global hybrid DFT on reproducible small models; energies/components, residuals, occupations, metric overlaps, gauge-related states, B→-B symmetry on nondegenerate time-reversal-symmetric branches |
| Vector potential | Uniform field construction, grid and callable inputs, parameter derivatives, pure gauge and nonuniform example, units and gauge conventions |
| AD | Differentiate fixed number of SCF iterations, field directions and at least one nonzero-reference or general parameter response; matched finite differences with a step sweep, tangent orthogonality, differentiated residual, physical current changes, reference/iteration convergence |
| Currents | Analytical harmonic reference, sign/occupation conventions, para+dia=total, orbital sum, gauge-origin convergence, phase and occupied-space unitary invariance of total, continuity/divergence. At zero field density response vanishes under the applicable symmetry assumptions |
| Field properties | Magnetic moment and magnetizability versus independent analytic/finite-field checks; flux on native element surfaces versus known manufactured flux, sign and units |
| Device and precision | Matched CPU/GPU finite-field and first-order response cases, scalar indexing disabled, ComplexF64 and representative ComplexF32 operations; actual native/staged XC availability; no silent host fallback |
| Visualization/export | General field input and individual orbital/component selection, actual Makie figure, check VTK coordinates/units/component orientation and field shapes; ParaView open/inspect when available |
| Optional decomposition | Only if attempted: 2D kernel/Poisson tests, manufactured toroidal/poloidal fields and reconstructions, divergence, centre/direction semantics, actual limitations |

Gauge-origin and discretization comparisons should use increasing resolution/box sizes, not assume exact finite-basis gauge invariance. Compare physically relevant quantities with dtype-, conditioning- and scale-aware tolerances, report mesh/iteration convergence, and verify independent references. Distinguish algorithm errors, finite-basis accuracy, SCF reference convergence and finite-difference truncation/cancellation. Degenerate branches and unavailable hardware must be identified, not hidden by weakened tests.

Test native and explicitly staged XC where available using M6 setup, matched library capabilities and derivative-order checks. Use selectable CPU/AMDGPU/CUDA routes and document actual backend, hardware, precision and failures. Do not enable mandatory vendor/visualization dependencies in default tests. Do not claim validation on untested GPUs or unsupported Libxc builds. Resolve directly relevant regressions when practicable; report existing pre-M7 failures separately.

## 10. Scientific benchmarks and reporting

Add reproducible benchmark driver(s) consistent with existing milestone structure, including:
- Ordinary real reference SCF and warmed complex finite-field SCF starting from it; report extra iterations, convergence, energies and timing.
- Differentiated iteration count sweep, primal and tangent residual/change diagnostics, current susceptibility error versus finite differences, selected current strength and magnetizability. Compare pure DFT, HF and hybrid DFT where feasible. Report what number of iterations was sufficient for the tested cases; do not conclude universal convergence from one observable.
- Representative exact and lumped metrics, FP64 and FP32 where meaningful, CPU and available GPU with matched numerical settings. Time magnetic actions, current generation and response end-to-end where useful. Report setup/compilation separately, synchronized GPU timings, hardware/library/thread settings and memory measurements honestly, without performance target.
- Accuracy studies for harmonic potential(s) and selected Gaussian models, especially gauge-origin dependence, grid and box convergence, finite-field versus zero-field susceptibility, current continuity and analytical checks. Use selected feasible cases rather than combinatorial parameter surveys.
- Demonstration of aromatic-like and antiaromatic-like model currents with figures/VTK exports and correct physical interpretation; report actual results even if they differ from anticipated tendencies.
- If optional decomposition explored, record attempted 2D kernel and decomposition, accuracy, failures, stopping stage and independently validated successes. If not attempted, say so plainly.

## 11. Deliverables and acceptance criteria

- New finite-field magnetic Hamiltonian and modern Schrödinger/HF/DFT solver integration, preserving general vector-potential design, existing numerical methods and CPU/GPU paths; no quantum-specific restrictions inserted into general numerical infrastructure.
- Fixed-iteration forward AD from converged reference with independently validated zero-field response for single-particle and representative restricted electronic structure models (HF, pure DFT and hybrid), plus directional and Cartesian response. Report actual convergence, known precision/backend/functional limitations and any unresolved failures explicitly.
- Independent grid-aware current fields, total and component/orbital current and response, divergence, orbital magnetic moment/magnetizability, local circulation diagnostic and simple element-surface integration.
- Tested Makie and VTK/ParaView examples, with documented availability checks and basic viewing instructions; no production-quality graphics requirement.
- Preserve default CPU suite and add targeted tests plus opt-in GPU/visualization examples. Include numerical references and reproducible benchmark inputs/raw outputs consistent with M1–6. Suggested files: test/test-milestone7.jl, test/test-milestone7-gpu.jl, benchmark/milestone7.jl and benchmark/milestone7-results/, modern magnetic/current visualization examples, docs/src/milestone7-results.md and a concise magnetic calculations guide. Adapt actual paths to existing repository conventions. Retain these instructions in docs/instructions/ as with earlier milestones if consistent with maintainer workflow.
- Explain user-facing APIs, conventions (charge current, magnetic units, gauge origin, susceptibility vs current, metric, occupied orbital representation, numerical accuracy), reference-state/AD workflow, example commands, actual supported configurations and outstanding research/optimization questions. Record environment details and precise test status.
- Legacy code remains pending M8. Future GIMIC rewrite remains an architecture motivation only. No required realistic molecular calculations, current integration UI or advanced topology.
- Optional decomposition has NO acceptance requirement. Stop and report unresolved issues as described in Section 8; a successful M7 does not imply a successful 2D Poisson/decomposition implementation.

A successful M7 establishes reliable foundations for electronic structure in general vector potentials, fixed-iteration magnetic response, and independently analyzable magnetic-current fields, ready for the subsequent legacy cleanup/documentation milestone and future magnetic-current software development.
