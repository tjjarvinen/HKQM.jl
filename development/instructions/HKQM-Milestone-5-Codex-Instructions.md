# HKQM.jl — Milestone 5: spin-restricted DFT, global hybrid functionals and differentiable exchange–correlation

## 1. Objective and starting point

Extend the merged numerical electronic-structure implementation to **spin-restricted Kohn–Sham DFT (LDA and GGA) and generalized Kohn–Sham DFT with global hybrid-GGA functionals**. Use Julia's Libxc.jl package as the exchange–correlation (XC) backend. Reuse the existing free-space Poisson and Helmholtz operators, exact/lumped Galerkin representation, nuclear potentials and isolated-system input, Gaussian/noninteracting initializations, Hartree–Fock exchange and SCF strategies.

A second equally important objective is to make the new XC calculations suitable for future property calculations and forward-mode automatic differentiation (AD). Expose pointwise derivatives of the XC energy density through third order where supported by Libxc; propagate ordinary and nested ForwardDiff dual numbers through the XC evaluator and its discrete energy/operator calculations, subject to the derivative-order budget. Provide post-processing access independent of a self-consistent solution. These are foundations for later magnetic response calculations, not an instruction to implement response theory now.

Repository: https://github.com/tjjarvinen/HKQM.jl

Milestone 4 was merged to `master` as PR #134, commit `e0cd6fe64100b1a322c5968f6865982d6e0794c0`. Use the **actual current merged master** as the starting point, including newer commits if present; do not resurrect the old development branch. Work on a new development branch based on that checkout (or the branch requested by the maintainer). Inspect repository instructions, status, tests, Project.toml, existing CI and documentation first. Preserve unrelated work and do not merge to master automatically.

Read the current versions of:

- `src/submodules/QuantumSystem/`: states, operators, Galerkin methods, electronic-structure solvers, density construction, initialization, isolated-system input and energy accounting. Inspect actual filenames and public APIs; do not assume earlier names remain unchanged.
- `src/submodules/HelmholtzKernel/`: grid/basis, mass matrices, element quadrature, derivative matrices, product projections, Green's operators and workspaces.
- `docs/src/milestone1-results.md`, `milestone2-results.md`, `milestone3-results.md`, `milestone4-results.md`, `galerkin-kernels.md`, `bound-states.md`, `hartree-fock.md`, `isolated-systems.md` and the theory documentation.
- Existing unit and regression tests, `examples/isolated-electronic-structure.jl`, `benchmark/milestone4.jl`, benchmark reference drivers, and `benchmark/milestone4-results/` (adapt paths if changed).
- Libxc.jl's actual installed version, supported functionals, derivative flags, high-level API and C-interface precision. Inspect DFTK's `src/DispatchFunctional.jl` for its Libxc/ForwardDiff adapter as a reference, especially the energy and potential derivative code. Do not depend on DFTK for the implementation.

Run/record baseline tests before changes when practical. Milestone 4 reports 690 passing assertions on Julia 1.10.14 and 1.13.5, 113 attempted physical calculations, and 82 converged runs. It is not expected that every M4 benchmark converges: Ne and H2O were not fully converged. The present milestone adds DFT functionality, not a general solution to those SCF problems. Repeat relevant regressions against the actual base.

## 2. Scope and explicit exclusions

### 2.1 Required

1. Spin-restricted LDA, GGA and global hybrid-GGA for isolated closed-shell atoms, ions and molecules with positive even electron number.
2. Standard Libxc functional selection by identifier; conventional named exchange/correlation pairs and standard combined functionals. Use installed metadata and canonical identifiers, not a separate hand-coded library of functional formulas.
3. Global exact-exchange fractions read from Libxc metadata; use full-range Coulomb HF exchange as already implemented. The pure semilocal case skips exact exchange.
4. Consistent discrete XC energy and weak Galerkin operator action, with both exact and lumped mass/projection settings. Prefer quadrature-point evaluation of the orbitals and density derivatives, and avoid explicit strong-form differentiation of Libxc output.
5. Shared HF/DFT SCF infrastructure and consistent total-energy accounting, both existing SCF strategies and initialization modes where applicable, explicit grid selection, convergence diagnostics and verbosity.
6. Standalone density/orbital XC evaluation, integrated XC energy, XC operator action, and explicit pointwise derivative data through order three when available.
7. ForwardDiff compatibility at the XC backend and discrete fixed-state energy/operator level, including nested dual numbers within the derivative-order budget, FP32/FP64 and other compatible real primal types using FP64 Libxc evaluations, and complex orbital coefficients.
8. Validation using independent analytical identities, finite differences and Psi4 reference calculations. Reuse the M4 benchmark infrastructure and grids where practical; store reproducible data and a concise M5 report.

### 2.2 Out of scope

- Range-separated or screened hybrids (CAM-B3LYP, HSE, LC, etc.). They are a later milestone, even though the Gaussian separable Coulomb kernel makes them mathematically interesting.
- Meta-GGA and hybrid meta-GGA, kinetic-energy-density or density-Laplacian-dependent functionals, and native Julia XC functional implementations. Study the generalized kinetic operator/meta-GGA issue separately.
- User-defined functional expressions, arbitrary user-weighted mixtures, user-set exact-exchange coefficients, custom Libxc external parameters, functional fitting/development, or arbitrary new XC backend. Standard pair selection is not a custom functional-development system.
- UHF/UKS, ROHF/ROKS, open-shell/fractionally occupied DFT, general spin polarization, finite-temperature DFT, noncollinear spin, periodic DFT. Preserve the existing M2/M4 one-electron Schrödinger path; do not label it a one-electron DFT calculation.
- Nonlocal correlation (VV10/rVV10), dispersion corrections, double hybrids, perturbative correlation, orbital-dependent functionals requiring mechanisms other than the allowed global HF exchange, potential-only functionals without a consistent energy, pseudopotentials, ECPs or reduced-core physics.
- General differentiation through the converged SCF solution, implicit/DFPT response solver, magnetic field/current response, excited states, optimized effective potential, forces, geometry optimization and nonlinear response observables. Do not claim to have implemented these because local derivative data are present.
- New adaptive SCF methods/DIIS, general initial-state selection, automatic grid generation, Laguerre outer elements, bubbles–cubes, fast multipoles, GPU migration, performance optimization project, new arbitrary-precision XC backend or special low-density regularization for higher derivatives.

The existing code supports operator actions and forward-mode differentiation in parts of its architecture; preserve these. Make future features possible without requiring them in M5.

## 3. Physics and energy conventions

Use atomic units internally. HKQM's existing positive Coulomb operator is

$$
(Cg)(\mathbf r)=\int\frac{g(\mathbf r')}{|\mathbf r-\mathbf r'|}d\mathbf r'.
$$

Reuse it with its established normalization; do not introduce an additional factor of 4π or a sign reversal when using the Poisson Green's operator.

For orthonormal spatial orbitals ψ_i with occupation two (i=1,…,Nocc), form the total electron-number density and its gradient

$$
\rho=2\sum_i|\psi_i|^2,\qquad
\nabla\rho=4\mathrm{Re}\sum_i\psi_i^*\nabla\psi_i,\qquad
\sigma=\nabla\rho\cdot\nabla\rho.
$$

Density is nonnegative and real, in bohr^-3; σ is nonnegative in bohr^-8. Use `n_spin=1` (unpolarized total density, not density of one spin channel). Do not use ψ² for complex ψ or divide the total density by two when passing to Libxc. When accepting complex orbital coefficients, the physical perturbations of density are real.

Let the local one-electron operator h include the kinetic energy, M4 nuclear attraction and any permitted external scalar potential. Define ordinary unscaled HF exchange energy and its positive exchange operator using the M3 conventions:

$$
K_{ij}=\iint\frac{\psi_i^*(\mathbf r)\psi_j(\mathbf r)
\psi_j^*(\mathbf r')\psi_i(\mathbf r')}{|\mathbf r-\mathbf r'|}d\mathbf r d\mathbf r',
\qquad
E_x^{\mathrm{HF}}=-\sum_{ij} K_{ij},
$$

$$
(K\psi)(\mathbf r)=\sum_j\psi_j(\mathbf r) C[\psi_j^*\psi](\mathbf r).
$$

If the existing operator has already absorbed a minus sign or occupation factors, map it explicitly to these formulas; do not blindly negate or multiply twice. Pure real and complex coefficients must obey the same physical conventions.

For a standard functional, Libxc supplies the semilocal energy per electron ε_xc^sl, with the functional's built-in semilocal coefficients **already included**. Use

$$
f(\rho,\sigma)=\rho\epsilon_{\mathrm{xc}}^{\mathrm{sl}}(\rho,\sigma),
\qquad E_{\mathrm{xc}}^{\mathrm{sl}}=\int f\,d\mathbf r .
$$

For a global hybrid let a_x be its metadata-derived full-range exact-exchange coefficient. For a pure LDA/GGA a_x=0. The electronic and total energies are

$$
E_H=\tfrac12\int\rho(\mathbf r)C[\rho](\mathbf r)d\mathbf r,
$$

$$
E_{\mathrm{el}}=2\sum_i\langle\psi_i|h|\psi_i\rangle+E_H
+E_{\mathrm{xc}}^{\mathrm{sl}}+a_x E_x^{\mathrm{HF}},
\qquad
E_{\mathrm{tot}}=E_{\mathrm{el}}+E_{nn}.
$$

The generalized Kohn–Sham operator has the form

$$
F=h+C[\rho]+V_{\mathrm{xc}}^{\mathrm{sl}}-a_xK .
$$

Use the same M4 point nuclear repulsion E_nn, even for smoothed electron–nuclear potentials. No change to physical nuclear charges, geometry, explicit electron counts, or external Gaussian-source conventions. Additional source charges do not alter the electron number implicitly. Report E_kin, E_nuc/external, E_H, E_xc^sl, unscaled and scaled HF exchange (as available), E_el, E_nn, E_tot and occupied Ritz eigenvalues. The sum of occupied eigenvalues is **not** the electronic energy; do not count Hartree or XC twice. Use direct energy terms as the primary calculation, not an eigenvalue-sum formula. If providing an eigenvalue-sum cross-check, explicitly subtract the occupied expectation values of Hartree and XC/exchange and add the corresponding energy terms.

The special internal HF endpoint has no semilocal contribution and a_x=1, and must reproduce M3/M4 RHF. The pure semilocal DFT endpoint has a_x=0 and does not compute HF exchange. These are model/dispatch regression endpoints, not user-defined hybrid functional inputs.

## 4. Libxc.jl backend, functional selection and metadata

### 4.1 Dependency and API

Add Libxc.jl (Julia package `Libxc`) with version compatibility bounds consistent with supported Julia versions and the existing project. Confirm actual exports and signatures against the resolved version. Record both Julia wrapper and underlying Libxc C library versions, dependency versions and any functional variant metadata in benchmarks.

The high-level interface currently uses a `Libxc.Functional` object, `Libxc.evaluate`, `Libxc.supported_derivatives`, family/kind information and hybrid metadata. Verify which call signatures and derivative ranges are available. For example, a version may support:

```julia
using Libxc
fx = Libxc.Functional(:gga_x_pbe; n_spin=1)
data = Libxc.evaluate(fx; rho=ρ, sigma=σ, derivatives=0:3)
```

This is an illustrative dependency call, not a promise that all installed versions or all functionals accept that exact derivative range. If necessary use a version-compatible high-level interface or the supported low-level wrapper for missing accessors. Avoid writing extensive custom C interfaces when Libxc.jl already provides them.

Implement a small internal representation of a standard functional or standard exchange/correlation pair. Resolve and validate identifiers once per calculation where practical. Accept standard single combined XC functionals and named conventional pairs. Permit supported separate exchange/correlation Libxc identifiers for standard pairs, without arbitrary weights, user-supplied exchange fractions or a general functional language. An ordinary semilocal pair (e.g. PBE exchange plus PBE correlation) is evaluated with both contributions and the energies and derivative fields summed. Do not produce unintended multiple combined-XC terms or add semilocal exchange separately to a combined hybrid.

Minimum examples: LDA (standard Slater exchange + a documented VWN correlation variant), PBE, BLYP or BP86, PBE0 and B3LYP. Include a GGA of particular relevance to magnetic-property research, e.g. KT2 if present with the required metadata and derivatives. Prefer an actual standard Libxc identifier/recipe; verify the precise functional name with the library. Typical identifiers include `lda_x`, `lda_c_vwn`, `gga_x_pbe`, `gga_c_pbe`, `hyb_gga_xc_pbeh`, `hyb_gga_xc_b3lyp`. A friendly named selector may be useful if it does not duplicate functionality. Avoid hard-coded values for Libxc exact-exchange fractions.

For global hybrids, ask Libxc for its classification and exact-exchange coefficient (e.g. `Libxc.is_global_hybrid` and `exx_coefficient` in supported versions). Distinguish from range separation using actual flags/accessors, not just the family name or whether a parameter is nonzero. Reject range-separated, double-hybrid/perturbative, nonlocal-correlation, meta-GGA, kinetic-energy, unsupported spin or potential-only models explicitly with a useful diagnostic. A hybrid's semilocal output is already appropriately weighted; **do not multiply by 1−a_x again**. If a global hybrid includes additional physics that HKQM cannot supply, reject it rather than evaluate a misleading partial model.

A ground-state solve requires a functional energy and first derivatives; further derivatives are optional when explicitly requested. Use capability checks for the installed functional and derivative order, including all necessary constituent functionals in a pair. Do not silently fill missing derivative terms with zero. LDA's σ derivatives may be mathematically zero, but unsupported derivatives of a GGA component are not zero.

### 4.2 Precision and memory

Libxc is evaluated in FP64 for **all** numerical types in this milestone. Extract the primal real input values and convert them to Float64 only at the backend boundary; convert energy and derivative values back to the promoted caller's real type for the surrounding calculations. Use the existing calculation's type for integration, Galerkin coefficients, mass and Green's operator actions wherever supported. No package-wide Float64 coercion.

- FP64: direct backend evaluation.
- FP32: backend in FP64, results converted back to FP32; the calculation remains FP32 outside the backend.
- Other real types, e.g. BigFloat, Double64 or future FP128: allow the same backend conversion where their conversions are defined, documenting that XC evaluation has FP64 accuracy and can overflow/underflow due to conversion. Higher precision in other operators does not make the Libxc part higher precision. Do not claim full arbitrary-precision eigensolver support.
- Dual numbers: preserve all perturbations; never attempt `Float64(dual)` as a substitute for differentiation. See Section 7.
- Complex orbital coefficients: use real physical densities, σ and real perturbations; do not send complex values to Libxc. Support orbital coefficients with complex dual-valued real/imaginary parts where existing operators permit; differentiate real-valued properties with respect to real perturbations.

Prefer batched evaluations over quadrature point arrays. Avoid creating a functional handle for every point. Use a sensible workspace/lifetime policy and do not share mutable handles in an unsafe threaded fashion. Do not turn this milestone into an optimization project, but avoid obvious prohibitively expensive allocations (dense global XC matrix or Hessian, or unconditional storage of all higher derivatives). Reuse M4 workspace conventions. Explicitly record numerical types, including unavoidable backend precision.

### 4.3 Low-density policy

For M5 retain the **existing Libxc threshold behavior** and defaults. If examining or recording the functional's default density/sigma thresholds is supported, do so. Do not add a separate arbitrary density floor, hard clipping or new regularization of higher derivatives, and do not fit or change the default threshold to obtain better benchmarks. Special treatment of low-density tails and potential derivative singularities is deferred until property/response milestones.

Compute densities as sums of norms at the quadrature points to avoid negative interpolated nodal densities. Check inputs for invalid/nonfinite values and ensure ordinary SCF integrations remain meaningful. Test derivative accuracy in smooth, positive, well-behaved density regions away from threshold transitions. Include small standard sanity observations at vanishing ∇ρ and in low-density regions with the ordinary functional evaluation; record nonfinite or threshold-sensitive behavior transparently and do not interpret a derivative across a cutoff as a smooth physical derivative. No requirement to obtain accurate second/third derivatives in extreme low-density tails, and no new custom threshold infrastructure required now.

Use real densities in atomic units at the interface, even if the user's grid coordinates or energies are unitful. Include unit-conversion tests.

## 5. Discrete density and weak Galerkin XC integration

### 5.1 GGA energy and operator

For LDA f=f(ρ); for spin-restricted GGA f=f(ρ,σ). Libxc returns `zk=ε_xc^sl` (energy per electron) and derivative data corresponding to the energy density f=ρ ε_xc^sl, not derivatives of zk. In particular

$$
v_\rho=f_\rho,\qquad v_\sigma=f_\sigma,
\qquad
V_{\mathrm{xc}}=f_\rho-2\nabla\cdot(f_\sigma\nabla\rho).
$$

The last expression is useful in continuum theory, but **implement the solver's XC action through the discrete energy variation**, avoiding explicit strong-form differentiation of v_sigma or second spatial derivatives of noisy projected fields. In a real or complex finite-element basis φ_a, the formal weak matrix is

$$
(W_{\mathrm{xc}})_{ab}=\int
\left[f_\rho\phi_a^*\phi_b
+2 f_\sigma\nabla\rho\cdot\nabla(\phi_a^*\phi_b)\right]d\mathbf r .
$$

For a trial orbital ψ and test function u this is equivalently

$$
\langle u,V_{\mathrm{xc}}\psi\rangle=
\int\left[f_\rho u^*\psi+2 f_\sigma\nabla\rho\cdot
(\nabla u^*\,\psi+u^*\nabla\psi)\right]d\mathbf r.
$$

Define the discrete operator by differentiating the actual quadrature approximation, not by discarding surface terms from a strong-form expression with discontinuous numerical derivatives. Elementwise first derivatives and consistent assembly handle the shared Lobatto degrees of freedom. Free-space decay remains the intended physical boundary condition; do not silently introduce hard-wall Dirichlet conditions at the finite box or claim the finite-box projected formula is an exact continuum strong-form field.

LDA is the same machinery with no gradient term. For GGA use gradients of the represented orbitals evaluated on the integration quadrature points (preferred), not an independently interpolated nodal approximation to the density. A quadrature rule configurable using the existing grid/integration interfaces should support resolving near-nuclear density changes. Use
`rho = 2*sum(abs2(ψ_i))` and `∇rho = 4*real(sum(conj(ψ_i)*∇ψ_i))` in the same point set. Use the same values and weights for the energy and potential; if the code uses an alternative consistent projected density representation, include its derivative/backprojection explicitly and justify it through discrete tests. Do not independently interpolate or differentiate the two paths so they cease to be derivatives of one another.

### 5.2 Matrix-free realization and mass convention

Prefer matrix-free local element actions with interpolation, derivative and transpose/backprojection factors already in HKQM. For quadrature points q let B map element nodal coefficients to values and D_d to physical Cartesian derivatives; w_q are physical volume weights. For real g_d=2 f_sigma ∂_dρ, the local weak XC matrix has the schematic form

$$
W_{\mathrm{xc}}=B^\dagger\mathrm{diag}(w f_\rho)B
+\sum_{d=1}^3\big[D_d^\dagger\mathrm{diag}(w g_d)B
+B^\dagger\mathrm{diag}(w g_d)D_d\big].
$$

Apply this to a vector using the factored actions, then assemble shared degrees of freedom and convert the weak result to coefficient-space operator action using the selected mass metric (schematically M^-1 W_xc c). Reuse existing mass-factor solves and workspace. Do not assemble a dense global matrix except tiny independent tests. Use the correct physical derivative scaling and quadrature Jacobian, and preserve the existing grid's length/energy convention.

Implement exact **and** lumped paths consistent with the existing definitions. Exact projection is the default for scientific benchmarks; both must be available to the user. The mass approximation and quadrature choices must be explicit, not silently switched by functional type. If the lumped path uses a different quadrature/density discretization from the exact one, derive the action from that same discrete energy, record its choices, and test separately. If only M changes between the two paths, use appropriate M for the coefficient action and metric adjoint. For any states u,v, verify metric Hermiticity
\(u^\dagger M V_{xc}v=(V_{xc}u)^\dagger Mv\).
Verify shared endpoints, anisotropic grid spacings and multiply-by-real-field properties.

For real perturbations δc_i of doubly occupied spatial orbital coefficients, when the discrete representation is held fixed,

$$
\delta E_{\mathrm{xc}}^{\mathrm{sl}}
=4\mathrm{Re}\sum_i\delta c_i^\dagger W_{\mathrm{xc}}c_i
=4\mathrm{Re}\sum_i\delta c_i^\dagger M V_{\mathrm{xc}}c_i.
$$

The factor 4 comes from occupation two and variation of a norm squared. Test this identity for real/complex coefficients with arbitrary (not necessarily normalized) fixed-state perturbations, using finite differences/ForwardDiff. If testing only orthonormalized perturbations account for the normalization derivative separately. Test the analogous consistency of total Hartree+XC+exchange energy and its fixed-state electronic operator where feasible. This is a more useful correctness check than matching total-energy numbers alone.

### 5.3 Reusable density/gradient helpers

Expose or adapt density and density-gradient functions to work from a fixed orbital block, at quadrature points or a documented grid representation. They should support complex orbitals and appropriate numerical types, and use existing gradient machinery. For direct density input allow the user to provide the appropriate density/gradient or σ data under documented conventions. Do not require a self-consistent result for XC post-processing. For standalone operations validate the system/grid shapes, units, charge/occupancy conventions and availability of derivatives.

Do not rewrite the M3 Hartree density or exchange projection merely for GGA. Preserve the existing accepted projection conventions; where the Hartree representation differs from XC quadrature, keep each term consistent with its own energy and avoid hidden changes to HF behavior. Explain that the weak GGA operator is the natural object for HKQM; a reported nodal local V_xc field is a separate representation, not necessarily equivalent to the assembled weak action. A pointwise strong-form V_xc output is not required in M5.

## 6. Explicit XC derivatives and post-processing

Support an explicit evaluation request for derivative orders 0,1,2,3 (or a range/subset supported by the installed API). Return only requested/necessary data by default; ordinary SCF does not need to evaluate third derivatives. Preserve derivative names or provide a documented mapping. For an unpolarized GGA:

| Order | Libxc field | Mathematical value |
|---:|---|---|
| 0 | zk | ε_xc^sl (energy per electron) |
| 0 | energy_density (derived, public naming may differ) | f=ρ zk |
| 1 | vrho | ∂f/∂ρ |
| 1 | vsigma | ∂f/∂σ |
| 2 | v2rho2 | ∂²f/∂ρ² |
| 2 | v2rhosigma | ∂²f/∂ρ∂σ |
| 2 | v2sigma2 | ∂²f/∂σ² |
| 3 | v3rho3 | ∂³f/∂ρ³ |
| 3 | v3rho2sigma | ∂³f/∂ρ²∂σ |
| 3 | v3rhosigma2 | ∂³f/∂ρ∂σ² |
| 3 | v3sigma3 | ∂³f/∂σ³ |

For LDA there are only the ρ derivatives. Make the zero/input-independent gradient terms explicit if a unified schema includes them. Preserve result shapes and dtype; for a single point versus arrays document the return structure. For supported standard multi-component pairs, sum energy densities and corresponding partials, with all component capabilities checked.

The requested orders refer to partial derivatives of the local energy density with respect to the independent variables ρ and σ. These are not by themselves the full spatial functional derivative, nor the derivative of an SCF solution. In particular, Libxc's fields for a global hybrid describe **only the semilocal part**; nonlocal exchange energy and operator/response cannot be supplied by Libxc density derivatives. Label outputs accordingly.

Provide independent fixed-state integrated energy and XC operator actions, permitting differentiation by AD as in Section 7. A useful optional convenience is a matrix-free directional derivative of the discrete XC operator/functional; do not construct dense grid-size Hessians or rank-three tensors. The semilocal functional derivatives through order three should be usable on represented density perturbations, either through explicit directional contraction helpers or the differentiable fixed-state API. The following continuum formulas (integrated using the actual discrete quadrature and gradient operators) describe the necessary chain rule.

For a real density variation η,
$$
\delta\sigma[\eta]=2\nabla\rho\cdot\nabla\eta,\quad
z_\eta=(\eta,\delta\sigma[\eta]),\quad
z_{\eta\zeta}=(0,2\nabla\eta\cdot\nabla\zeta).
$$

Write df, H_f and T_f for the local first, second and third partial derivative arrays with independent variables (ρ,σ). Then
$$
DE[\eta]=\int df\cdot z_\eta\,d\mathbf r,
$$
$$
D^2E[\eta,\zeta]=\int
\big[z_\eta^T H_f z_\zeta+df\cdot z_{\eta\zeta}\big]d\mathbf r,
$$
$$
D^3E[\eta,\zeta,\chi]=\int\big[
T_f[z_\eta,z_\zeta,z_\chi]+
z_{\eta\zeta}^TH_f z_\chi+
z_{\eta\chi}^TH_f z_\zeta+
z_{\zeta\chi}^TH_f z_\eta
\big]d\mathbf r .
$$

The additional terms arise because σ is quadratic in the gradient. For a fixed-orbital perturbation the density is also quadratic in coefficients and the chain rule must include its variations. The AD implementation should supply these factors automatically when computing density and σ from orbitals. Do not confuse raw Libxc partials with the integrated GGA response kernel.

For example, the first variation of GGA weak operator coefficients at fixed discretization is
$$
\delta v_\rho=f_{\rho\rho}\eta+f_{\rho\sigma}\delta\sigma,\quad
\delta v_\sigma=f_{\rho\sigma}\eta+f_{\sigma\sigma}\delta\sigma,
$$
$$
\delta g_d=2(\delta v_\sigma)\partial_d\rho+
2v_\sigma\partial_d\eta .
$$

Use these as independent references to AD. Explicit nonlinear response observables, orbital relaxation and derivatives of the converged state remain out of scope.

## 7. ForwardDiff-compatible Libxc evaluation

### 7.1 Reference design and type handling

DFTK implements a Julia wrapper around Libxc in `src/DispatchFunctional.jl` (see references). It extracts primal values and obtains one higher analytic derivative order from Libxc, contracts derivatives with ForwardDiff perturbations, and reconstructs the dual-valued output. DFTK uses its generic Julia functional implementation for some numeric types/nested cases. HKQM instead uses the Libxc FP64 backend for all primal numerical types in this milestone and should extend the approach within the explicit third-order derivative budget. Use DFTK as a reference, not a hard dependency or an assumption its current code already meets M5's third-order goals. If adapting code, follow its license, retain required notices and credit. Implement using the actual compatible ForwardDiff and Libxc APIs.

For a single dual layer with tag T, N-component perturbations, consider
$$
\tilde\rho=\rho+\sum_{k=1}^N\varepsilon_k\delta_k\rho,
\qquad
\tilde\sigma=\sigma+\sum_{k=1}^N\varepsilon_k\delta_k\sigma.
$$

Then the energy density is reconstructed as
$$
\tilde f=f+\sum_k\varepsilon_k
(f_\rho\delta_k\rho+f_\sigma\delta_k\sigma).
$$

For the first-order coefficients,
$$
\tilde f_\rho=f_\rho+\sum_k\varepsilon_k
(f_{\rho\rho}\delta_k\rho+f_{\rho\sigma}\delta_k\sigma),
$$
$$
\tilde f_\sigma=f_\sigma+\sum_k\varepsilon_k
(f_{\rho\sigma}\delta_k\rho+f_{\sigma\sigma}\delta_k\sigma).
$$

For second-order coefficients use third partial derivatives analogously. More generally, for a mixed partial g=∂^(a+b)f/(∂ρ^a∂σ^b),

$$
\delta_k g=(\partial_\rho g)\delta_k\rho+
(\partial_\sigma g)\delta_k\sigma.
$$

Extract each `ForwardDiff.value` and `ForwardDiff.partials` using version-correct methods. Reconstruct the original tag, partial count and promoted value type (including inner duals) without losing tag/perturbation structure. For mixed dual/nondual inputs and compatible types, promote them or explicitly seed constants with zero perturbation; avoid restricting all inputs to identical pointer array types unnecessarily. Support array input and multiple directions (chunk size >1), not just one manually seeded derivative.

Represent derivatives compactly by small local fields indexed by order and variable counts, not arbitrary dense spatial tensors. A recursive implementation can peel one outer dual layer, evaluate the requisite derivative fields with one extra order as functions of the inner primal values (which may themselves be duals), and reassemble the outer dual with their analytic contractions. Only at the base real layer perform the FP64 Libxc call, converting outputs to the appropriate primal type. The design may use batched or cached evaluations to avoid unnecessary repeated calls, but correctness takes priority over optimization.

**Energy per electron vs energy density:** AD of f must use v_rho and v_sigma (derivatives of f). Never attach f_rho to a dual output whose primal is zk. If exposing zk for differentiable inputs, compute an appropriately differentiable ε=f/ρ in a well-defined supported positive-density region, or make zk explicitly raw/primal-only and clearly document that the differentiable energy API returns f. Do not divide by zero or silently misrepresent the derivative order. Pointwise energy per electron and energy density both need documented semantics.

### 7.2 Derivative-order budget

Require explicit derivative orders up to three when supplied by the backend/functional. AD of a field of base order m with n nested dual layers requires derivatives through order m+n. Thus mandatory supported cases, when all required derivatives are available, are:

| Base field | Explicit order | Additional nested AD layers |
|---|---:|---:|
| Energy density f | 0 | up to 3 |
| First derivatives f_ρ, f_σ | 1 | up to 2 |
| Second derivative fields | 2 | up to 1 |
| Third derivative fields | 3 | 0 required |

A call asking for order three with active dual inputs may need fourth or higher derivatives **even if only one active dual layer is present**. Do not fabricate these or silently drop partials. Provide a clear error or appropriately separate primal-only explicit derivative calls from AD calls. If installed Libxc supports more derivatives, additional orders are not required now; keep architecture open to extension. Distinguish missing functional capability from exceeding M5's supported derivative budget. Missing family contributions and intentionally zero LDA σ derivatives are not the same as unavailable partials.

For nested duals, account for both independent perturbation directions and second/third mixed products. Test at least nested energy Hessian and third directional derivative, and differentiation of first derivative/potential coefficients twice. The surrounding numerical Galerkin density/gradient/energy calculations must remain generic. Do not detach derivatives through helper constructors, convert Dual arrays to primal outside the XC boundary, or strip imaginary/dual components of orbital coefficients. For linear mass/derivative maps, preserve arithmetic type and correct metric.

The derivative support is for **fixed input orbitals/density, fixed numerical grid, fixed functional parameters**, and their energy/operator calculations. AD through a converged nonlinear SCF, eigensolver, nuclear-coordinate-dependent grid or functional external parameters is not an M5 acceptance requirement. Existing geometry/unit/precision behavior should not regress. For a global hybrid, preserve fixed-state exact-exchange operator/energy AD where the existing M3 machinery already supports it and validate representative hybrid fixed-state derivative consistency if practical. Do not differentiate its nonlocal exchange as if it were a density-only Libxc functional.

## 8. Public API and existing SCF integration

Use the actual established API style; the following examples illustrate capability, not exact required names.

```julia
# Standard pair or named standard functional, no arbitrary mixing weights.
xc = XCFunctional(:gga_x_pbe, :gga_c_pbe)
xc_hybrid = XCFunctional(:hyb_gga_xc_pbeh)

result = dft(system; grid=grid, functional=xc_hybrid,
             nuclear_potential=Gygi(; a=2.0),
             charge=0, verbosity=1)

# Post-processing of a fixed state; no SCF needed.
density_data = xc_density(orbitals; grid=grid, quadrature=quad)
data = evaluate_xc(xc, density_data; derivatives=0:3)
energy = xc_energy(xc, orbitals; grid=grid, quadrature=quad)
operator = xc_operator(xc, orbitals; grid=grid, quadrature=quad)
```

Use small composable types/functions rather than a second quantum-system hierarchy. Reuse AtomsBase input, validated unitful geometry, explicit grid, charge/electron-count handling, nuclear models, repulsion, external fields, existing result structures or compatible extensions, verbosity and explicit starting states. Standalone XC utilities also accept fixed densities/gradients or orbital sets without requiring an AtomsBase system. No default grid generator.

For SCF calculations support positive even electron counts with double occupation only. Reject unsupported odd-electron/open-shell requests clearly; existing one-electron fixed-Hamiltonian Schrödinger functionality remains available through its own interface. Do not use the HF one-electron no-interaction shortcut to claim one-electron DFT. Preserve the original generic external-potential pathways and old HF behavior.

Refactor the **minimum shared mechanism** needed to allow adding a density-dependent XC operator and a selectable exact-exchange term to the M3 solver. Reuse the direct and nested SCF strategies, solver shifts, damping, convergence/residual checks, mass option, explicit/user-supplied and Gaussian/noninteracting initial guesses, stop reasons and result semantics. For direct updates, recompute Hartree and semilocal XC from the current occupied orbitals/density; compute exchange only if required. For nested updates, ensure the fixed density/exchange operator is frozen throughout an inner eigensolve as appropriate and updated at the correct outer iteration. Keep the final energy and the residual consistent with the final orbitals, not a previous frozen Hamiltonian. For pure LDA/GGA the effective Hamiltonian is local in continuum KS theory; a global hybrid also has nonlocal HF exchange. Both can use the existing Helmholtz-preconditioned/fixed-point machinery once the operator action is correctly formed.

Write down the existing solver's negative-energy/shift convention and verify new DFT use does not reinterpret positive orbital energies or introduce unintended constant potential shifts. The existing bound-state algorithm targets localized bound states; report unsupported/unconverged cases faithfully, do not force convergence to arbitrary energy values. Use matched damping/settings from M4 where appropriate. No general SCF redesign or virtual orbitals.

Include a quiet path, useful iteration output with energy and residuals under verbosity, result metadata (functional identifiers, wrapper/backend version, exact-exchange fraction, supported methods, mass/quadrature/precision), and any failure reason. Preserve explicit solver overrides. Report the energy contributions correctly for systems with extra external potentials.

## 9. Verification and regression tests

Keep ordinary CI deterministic, inexpensive and independent of external electronic-structure codes. Separate identity/implementation regressions from exploratory accuracy benchmarks. Use numerical tolerances justified by precision and actual quadrature approximation, not arbitrary tolerances loosened to make tests pass. Report unavailable capabilities rather than silently skipping required tests. All M1–M4 regressions must remain in the suite.

### 9.1 Backend and type tests

- Supported standard LDA, GGA, global hybrid and standard pair identifiers; inspect metadata; check PBE0 and B3LYP fractions against their canonical definitions; reject unsupported families, range separation, nonlocal correlation, perturbative/double hybrid, unsupported energy/derivative requests and invalid inputs.
- Evaluate 0:3 derivative data for representative LDA and GGA (e.g. LDA exchange, PBE exchange/correlation) and a standard hybrid semilocal component where the backend supports them. Confirm field names, units and sizes, derivative capabilities and pair addition. Directly compare to Libxc for FP64 and expected precision conversion for other types.
- Independent analytical LDA exchange reference (spin-unpolarized):
  $$ f=-A\rho^{4/3},\quad A=\tfrac34(3/\pi)^{1/3}. $$
  Compare f_ρ=−(4/3)Aρ^(1/3), f_ρρ=−(4/9)Aρ^(−2/3) and f_ρρρ=(8/27)Aρ^(−5/3) over representative positive densities. Verify zk=f/ρ separately.
- For GGA compare first, mixed second and third partials to independent central finite-difference checks of lower derivatives in smooth regions (step sweep to identify truncation vs roundoff); verify symmetry of mixed partials. Choose physically reasonable ρ, σ values, do not test derivatives across backend thresholds.
- FP32 and FP64, type promotion, other real type evaluation via FP64 boundary (e.g. BigFloat output with documented FP64 backend); no claim of high-precision Libxc. Ordinary LDA/GGA evaluation at vanishing gradients and low density under backend defaults.
- ForwardDiff derivative of f with respect to both inputs, vector chunk/multiple partials, constant+dual mixed input, nested Hessian, third directional/mixed derivatives, derivative of first coefficients through second AD order, derivative of second fields once. Include FP32 primal duals and FP64 duals, and if practical another supported primal type. Test multiple tags and no perturbation loss or false precision claims.
- Verify derivative-budget errors including unsupported derivative order/capability rather than silently zeroing. Test complex-valued orbital coefficients feeding real densities and `Complex{Dual}` orbital perturbations.

### 9.2 Discrete variational tests

- Compare quadrature XC energy and small weak operator matrices/actions against a separately implemented high-order quadrature reference; cover LDA/GGA, actual shared nodes, anisotropic grid, different quadrature orders and a nuclear-region field. Test exact and lumped separately.
- Check real/nonnegative density, occupation two, ∇ρ analytic reference and normalizations for representative Gaussian/other smooth states. Complex phase invariance and occupied-unitary rotation invariance for the density and semilocal XC. Verify consistent atomic-unit conversion.
- Metric Hermiticity in both exact/lumped cases. Verify the fixed-state orbital derivative of E_xc^sl equals the weighted potential action with the factor four, for real and complex perturbations. Use finite differences over a step sweep and AD with fixed grid and state geometry.
- Check the second and third integrated functional directional variations (Section 6) against independent contractions or finite differences of lower-order derivatives and AD. At least one LDA and one GGA example in well-conditioned density regions. Check XC operator first derivative using the explicit δv/δg formula as a reference; test another AD layer where the backend has third-order data. Use matrix-free directions, not dense global Hessians.
- Include functional composition/energy accounting and exact-exchange endpoint tests: internal zero-semilocal/100% HF model reproduces M3/M4 HF, and pure semilocal/zero-exchange route agrees with corresponding ordinary DFT; verify HF exchange not evaluated in pure DFT (small instrumentation or appropriate structural test).
- Confirm global hybrid semilocal coefficients not rescaled a second time; e.g. compare the hybrid energy components on fixed orbitals to independent Libxc semilocal integration plus M3 exact exchange times the extracted fraction. Verify the analogous operator action and representative fixed-state derivative consistency.
- Verify direct and nested strategies on simple physical systems, noninteracting/Gaussian/user seeds, exact/lumped option, quiet/verbose paths, existing failure semantics and positive-even-electron validation.

### 9.3 Small physical SCF regression cases

At minimum demonstrate working LDA, GGA and global hybrid GGA on tractable isolated closed-shell systems, including He (atomic) and H2 (molecular). Exercise the actual user-facing AtomsBase path with an explicit grid and M4 nuclear model. Use deterministic M4 geometries and chosen grid/tolerances; use actual converged measurements as reference for regression judiciously, with independent context. Use tests not so heavy as to make routine CI impractical. Compare selected direct/nested and exact/lumped runs with the same model/grid/thresholds. Preserve all M1–M4 tests and runnable examples. Benchmark broader cases separately.

## 10. Scientific validation and reference calculations

### 10.1 Systems, functionals and configurations

Reuse M4 exact geometries, nuclear charges, electronic counts, unit conventions and appropriate grid definitions. Inspect `systems.toml` and run data rather than reconstruct a similar but different geometry. A sensible progression is:

| System | Electron count | Objective |
|---|---:|---|
| He | 2 | Basic numerical DFT/energy/derivative and exact exchange |
| Li+ | 2 | Compact shell, ionic and charge validation |
| Be | 4 | Two radial s shells, comparison with M4 |
| Ne | 10 | Core/valence and p block, record convergence limits |
| H2 | 2 | Molecular DFT and nuclear repulsion, use M4 fixed R=1.4 bohr |
| HeH+ | 2 | Heteronuclear and charged molecule |
| H2O | 10 | Noncollinear polyatomic system, record convergence limits |

H, He+, H2+ remain one-electron Schrödinger regressions rather than closed-shell DFT benchmarks. Do not artificially doubly occupy them.

Use a staged, resource-conscious study, not the full Cartesian product of all parameters. Core cases are He and H2 with LDA, PBE and PBE0; add B3LYP and at least another GGA (BLYP/BP86 or KT2) on representative cases. Verify at least PBE0 and B3LYP as standard global hybrids by actual solver or fixed-state integration plus a converged representative calculation where practical. Attempt remaining systems primarily with PBE and one hybrid where resources permit; prioritize Be, Li+ and heteronuclear molecules. Attempt Ne/H2O on tractable grids/parameters; their unresolved SCF convergence is not a requirement to fix in this milestone. Record attempted failures or resource blockers, not fabricated data.

Use the existing Gygi or Harrison molecular nuclear potential with explicitly resolved parameters. Reuse relevant M4 grids to allow controlled HF/DFT comparisons. This is not a new nuclear-model/grid milestone. Include at least a limited matched spatial refinement and local XC quadrature refinement for a representative atomic and molecular case to check that the new XC integration is not a hidden accuracy bottleneck. If using a smoother model for exploration, record it; do not tune a smoothing width to fit a point-Coulomb energy accidentally. Primary benchmarks use exact mass unless explicitly performing matched lumped comparisons. Use the existing solver choices, damping, precision, seed/verbosity/tolerances and record them. Do not change solver physics to force reference agreement.

### 10.2 Independent Psi4 (and available numerical reference) data

Extend M4's reproducible Psi4 driver for restricted DFT/global hybrid (unrestricted references not appropriate here). Calculate conventional point-Coulomb references on identical fixed geometries/charge/spin with verified functional definitions, integration grids, SCF tolerances and basis sequence. Reuse the existing reference environment and the cc-pVTZ/QZ/5Z sequence where affordable. Tighten radial/angular numerical XC grids in representative Psi4 cases to estimate reference quadrature sensitivity separately from orbital basis sensitivity. Record actual method and versions (including functional identifiers, exact-exchange fraction, B3LYP VWN variant, whether density fitting is used, and basis representation); use conventional exact exchange where feasible and label any approximations. Check signs and consistent electronic and nuclear repulsion accounting.

Compare total and electronic energies, orbital energies where well-defined, and energy components as available: kinetic, attraction, Hartree, semilocal XC, scaled HF exchange. Compare density shapes or common-point profiles on selected cases with the M4 diagnostics when practical. Record XC integral/energy or operator action comparison on fixed density/orbitals where practical, with matching functional and numerical model. If independent numerical same-Hamiltonian values are readily available (e.g. compatible literature/HelFEM datasets), include selected examples after checking the functional, smoothing, geometry and precision match. Do not require HelFEM for every case or treat a conventional point-Coulomb calculation as a same-smoothed-Hamiltonian reference. The reference code might report a combined XC energy including exchange; map definitions explicitly in the report.

Distinguish:
1. Independent analytic/direct Libxc validation and discrete variational consistency.
2. Same-model refinement/reference comparison.
3. Cross-code point-Coulomb differences containing nuclear smoothing error, external basis and DFT quadrature errors, plus HKQM discretization/SCF error.
4. Observed numerical convergence and robustness.

No blanket microhartree agreement is required; independent reference accuracy and model consistency determine meaningful precision. Keep unconverged values for diagnosis clearly marked; do not include them in tight accuracy claims. If external execution is blocked, provide the validated driver, record the blocker, and do not invent results.

### 10.3 Benchmark data and reporting

Add compact tracked scripts/results following M4 conventions (suggested `benchmark/milestone5.jl`, `benchmark/milestone5-results/`, `docs/src/milestone5-results.md`; adapt to actual conventions). Store structured, reproducible records, including:

- Exact geometry ID, charge/electron count, nuclear potential family and resolved parameters, grid axes and polynomial degrees, mass option, local XC and general quadrature settings, Poisson/Helmholtz settings.
- Functional selector, canonical Libxc identifiers and version, family/kind, exact exchange fraction, derivative capabilities, precision type and FP64 backend, named variant conventions, threshold defaults if accessible.
- SCF strategy, starting states, residual/energy tolerances, damping, shifts, iteration count, converged/iteration-limit/time-limit/error status and reason.
- E_kin, E_nuc, E_external, E_H, E_xc^sl, unscaled and scaled E_x^HF, E_el, E_nn, E_tot, occupied energies, residual/orthonormality diagnostics, reference IDs and signed/absolute deviations with uncertainty/context.
- Representative density/gradient diagnostics, fixed-state derivative/AD verification errors and type observations.
- Setup/solve wall time, iteration counts, optional workspace/memory observations, thread count, hardware, Julia/dependency versions and exact base/tested git revisions. State JIT/warmup methodology; optimization is not the goal.
- Reproduction commands, test data schema and nullable fields for measurements not available. Preserve failed attempts and skip reasons. Avoid large caches and array dumps, and distinguish missing data from zero.

Summarize numerical observations (including unresolved stability/accuracy concerns) and whether Libxc derivatives/Dual support work for each tested functional, exact/lumped and precision combinations. Report actual values only; no accuracy claims inferred solely from convergence.

## 11. Documentation and deliverables

Update public docstrings, README and relevant documentation index; distinguish working RKS/global hybrid DFT from deferred functionality. Provide a runnable isolated atom/molecule DFT example, with actual output from successful tests/runs and clear units. Suggested coverage:

1. Standard named/PBE exchange+correlation selection and PBE0/B3LYP global hybrid; explicit grid, nuclear potential, charge, initial guess, solver/verbosity and result energy components.
2. Standalone XC on a fixed density or orbital block; pointwise derivative order 0:3 example; distinguish energy per particle and energy density, and local partial derivatives vs integrated functional derivative and hybrid nonlocal exchange.
3. ForwardDiff example for a fixed-state XC energy derivative and a higher derivative/operator action; demonstrate type retention, limits of nested dual order, and FP64 backend behavior for every primal type. Show invalid unsupported functional/derivative requests with useful errors.
4. Weak Galerkin formula, exact/lumped consistency and quadrature choices, mass-metric convention, charge/spin limitations, nuclear smoothing and point-reference caveats.
5. Test commands, independent Psi4/reference reproduction environment, fixed geometries, datasets and results report with links.
6. Explicitly list deferred features: range-separated hybrid, meta-GGA/native Julia functional development, open-shell DFT, specialized low-density threshold handling, differentiation of converged SCF, magnetic response, grid and performance optimization.

Suggested results report sections: baseline and tested revisions; changed public APIs; backend capability/types; mathematical/AD checks; energy/operator variational consistency; SCF and independent-reference tables; grid/quadrature/mass comparisons; failures and uncertainties; next steps and commands. Include existing/new test totals and versions. Run the documentation build if available. Use actual current repository paths, not guessed ones.

## 12. Completion criteria

- [ ] Started from merged M4/master, recorded baseline and final tested commits, no unrelated changes and no automatic merge.
- [ ] Standard spin-restricted LDA/GGA and global hybrid-GGA work with AtomsBase or existing grid-based APIs, explicit grids and nuclear models. Supported/unsupported functional metadata and hybrid fraction are correctly handled.
- [ ] Shared HF/DFT SCF machinery and total-energy convention verified against RHF endpoints, direct/nested and seed options retained where applicable; no regression of M1–M4.
- [ ] Libxc semilocal energy/first derivatives integrated consistently with matrix-free Galerkin action, exact/lumped metric Hermiticity and fixed-state energy variations verified.
- [ ] Explicit derivative data through third order for representative supported functionals, unavailable/budget-exceeding requests error clearly; pointwise-vs-integrated and hybrid-vs-semilocal distinctions documented.
- [ ] ForwardDiff single and nested dual layers tested through the third energy-derivative budget, first/second coefficient derivative propagation tested, FP32/FP64 and complex orbital support verified under existing operator constraints. Other compatible real types can use the FP64 backend without claiming higher XC precision.
- [ ] No specialized low-density modifications: default Libxc handling retained; useful ordinary sanity tests and smooth-region derivative checks, with limitations recorded.
- [ ] Standalone post-processing utilities and runnable atom/molecule examples; no SCF differentiation or magnetic response claim.
- [ ] At least practical successful He and H2 LDA/GGA/global hybrid calculations; broader functional/system attempts including Ne and H2O recorded. Reference workflow and comparisons executed where feasible, with point/smooth distinction and any blockers/failures documented.
- [ ] Scientific verification dataset, benchmark scripts and report with reproducible commands, test results and limitations. No arbitrary requirement that all physical cases reach a particular accuracy or convergence threshold.

## 13. Implementation order

1. Inspect actual master, tests, solver/metric and existing benchmark APIs; record baseline.
2. Add Libxc dependency and validated standard functional adapter, supported derivative access and global-HF metadata. Implement explicit 0–3 pointwise outputs and FP64 boundary conversions; independent analytical and finite-difference tests.
3. Add type-generic ForwardDiff adapter (single and nested duals, order budget, energy-density convention), test independent pointwise derivatives before integrating into SCF.
4. Adapt density/gradient evaluation at quadrature points; implement consistent LDA then GGA discrete energy and weak operator action, exact/lumped options, standalone post-processing and variational/AD tests including complex states.
5. Add shared SCF model selection and semilocal/hybrid energy accounting; validate internal HF and pure DFT endpoints, then real He/H2 calculations and solver/initialization comparisons. Add additional representative standard functionals and systems.
6. Extend Psi4 driver, execute fixed-model/point-reference benchmark studies and representative refinements; record actual failures and costs. Do not expand scope to convergence algorithm development.
7. Run full regression tests, examples, documentation build, inspect final diff and produce results report. Give a clean branch ready for maintainer review.

## 14. References and implementation guidance

- HKQM.jl master and M4 merge: https://github.com/tjjarvinen/HKQM.jl ; https://github.com/tjjarvinen/HKQM.jl/pull/134 ; https://github.com/tjjarvinen/HKQM.jl/blob/master/docs/src/milestone4-results.md .
- Libxc.jl source and usage: https://github.com/JuliaMolSim/Libxc.jl . Check dependency-version-specific API and supported derivative metadata. Low-level third-derivative bindings: https://github.com/JuliaMolSim/Libxc.jl/blob/master/src/gen/api.jl .
- Libxc documentation (energy per particle vs volume, partial derivative conventions and hybrid metadata): https://libxc.gitlab.io/manual/ and https://libxc.gitlab.io/manual/libxc-5.1.x/ . Verify against the underlying library version.
- DFTK Julia adapter reference: https://github.com/JuliaMolSim/DFTK.jl/blob/master/src/DispatchFunctional.jl ; relevant expanded derivative support PR https://github.com/JuliaMolSim/DFTK.jl/pull/1287 . Inspect current implementation and associated tests/license. DFTK's implicit SCF differentiation example https://docs.dftk.org/stable/examples/forwarddiff/ is context for a later milestone, not a requirement here.
- ForwardDiff dual number representation and perturbation-safe tags: https://juliadiff.org/ForwardDiff.jl/latest/dev/how_it_works.html .
- Reuse the HKQM M1–M4 documentation and validated nuclear-model/reference literature from the M4 instructions. Consult the current Psi4 documentation for integration-grid, functional and SCF configuration; do not assume defaults/functional variants match Libxc.

---

**Desired result:** HKQM can perform independently benchmarked, closed-shell LDA, GGA and global hybrid-GGA calculations using the same Green's-function solver and established nuclear potentials as HF. Its discrete XC operators are consistent with the integrated functional energy, the Libxc interface exposes derivatives through third order and supports correct forward-mode dual-number propagation at the fixed-state level, and the resulting density/orbital data and differentiation machinery are ready for later property and magnetic-response work.
