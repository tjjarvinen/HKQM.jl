# HKQM.jl — Milestone 4: isolated atomic and molecular electronic structure

## 1. Objective and starting point

Extend the validated numerical Schrödinger and restricted Hartree–Fock (RHF) implementations of Milestones 2 and 3 from generic model potentials to **real isolated atoms and small molecules supplied through AtomsBase**. Implement three smooth electron–nuclear potentials (Harrison, Gygi and Gaussian), atom-centered Gaussian starting orbitals, nuclear repulsion and reproducible comparisons with independent electronic-structure results.

A second equally important scientific objective is to characterize how accuracy depends on the numerical basis and nuclear smoothing. Collect sufficiently detailed data to support a future automatic grid-selection method. Do not implement that method or claim a universally reliable default grid in this milestone.

Repository: https://github.com/tjjarvinen/HKQM.jl. Milestone 3 has been merged to `master`. Start from the actual current checkout of the merged implementation and inspect repository instructions, branch status, tests, and CI before changing anything. Use a new development branch based on the merged work (or the branch requested by the maintainer). Do not merge to master automatically. Record the base commit and final tested commit. Preserve existing work and unrelated user changes. Do not resurrect the old development branch in preference to the merged implementation.

Read the current versions of:

- Milestones 1–3 results, accuracy documentation, bound-state and Galerkin-kernel documentation, and examples.
- `src/submodules/QuantumSystem/` (especially `utils.jl`, `electronic_structure.jl`, `quantum_states.jl`, `operators.jl`, `galerkin-operators.jl`, `solvers.jl` and the entry point; adapt paths to the actual checkout).
- `src/submodules/HelmholtzKernel/` (grid construction, basis conventions, exact/lumped metrics, quadratures, Green's operators and workspaces).
- `src/nuclearpotential.jl`, the legacy nuclear-potential helpers, legacy SCF and their call sites; inspect the full repository for methods, exports, docs and tests.
- `Project.toml`, AtomsBase compatibility bounds, tests and benchmark infrastructure.

Run the existing tests before modifications if possible. Record Julia version, dependency versions, platform, existing failures and test count. The prior milestones are the foundation, not a second solver to replace.

### 1.1 Agreed work

1. AtomsBase-compatible input for isolated systems, explicit grid, unit-aware coordinates, nuclear charges, overall charge and electron counts.
2. One modern implementation each of Harrison, Gygi analytic norm-conserving (ANC), and Gaussian-smoothed nuclear potentials.
3. Retire unneeded, untested legacy Harrison implementations; migrate necessary tested or supported callers rather than maintain competing formulas.
4. Generic signed Gaussian electrostatic sources, also at positions other than nuclei, usable in a future reduced-electron model.
5. Practical deterministic atom-centered Gaussian initial guesses; support both direct RHF initialization and the existing noninteracting initialization where feasible.
6. Reuse Milestone 2 one-electron solver and Milestone 3 closed-shell RHF solver, including their selectable solvers, convergence information and verbosity. Add consistent electronic and total energy accounting with point nuclear repulsion.
7. Validate local potential mathematics, integration and electronic structure. Obtain independently computed Psi4 references; use selected published HelFEM/HeLFEM results where appropriate, and available historical Harrison results.
8. Carry out quantitative grid/smoothing convergence studies and store structured data, configuration, scripts and a scientific results report for review.
9. Maintain tests and documentation; provide callable accuracy checks and user-facing examples.

### 1.2 Out of scope

No UHF/ROHF implementation, spin-polarized or fractional-occupation calculations, general open-shell atoms, DFT, virtual-orbital research, general initial-state selection, automatic symmetry selection/projection, DIIS or major solver redesign. No magnetic field/response implementation, AD through converged SCF, nuclear gradients, geometry optimization, relativistic corrections, physical finite-size nuclei, fitted pseudopotentials, frozen-core exchange/orthogonality model, or actual reduced pi-electron benzene calculations. No periodic electronic structure, automatic grid generation, bubbles–cubes, new adaptive basis, fast multipoles, GPU migration or performance-engineering project.

Preserve compatibility with these future directions. In particular, work toward magnetic-current calculations by characterizing orbital and density quality as well as total energies. Do not represent a good ground-state energy as validation of magnetic response.

## 2. AtomsBase interface and physical conventions

### 2.1 Structural input

Use the installed/supported AtomsBase interface, not the fields of a particular concrete system type. Prefer an `AbstractSystem` entry point using public accessors, including atomic positions, atomic numbers, and periodicity. Reuse the project's current AtomsBase/Unitful integration and version bounds. Verify actual API names against the installed package rather than guessing.

- Accept a single atom, atomic ion, or molecule in an isolated 3D configuration, with arbitrary orientation and translation. Reject any periodic direction, invalid atomic number, missing/invalid coordinates, and coincident physical nuclei clearly.
- Convert coordinates to the grid's native length units and to atomic units for potential evaluation and energy calculations. Use atomic units internally for physics; keep the established package boundary conversions. Do not assume input Ångström values are bohr. Accept unitful coordinates from AtomsBase; a lower-level atomic-unit interface may accept bare numerical coordinates if explicitly documented.
- Nuclear charge Z is the chemical atomic number in the all-electron models. Do not infer it from partial charges, nominal oxidation state, atom mass, a classical calculator's charge or arbitrary species metadata. Do not quietly reinterpret species as ECPs. If ghost centers or other special species cannot be handled, state/reject that limitation.
- Preserve atom identity, order and position in resolved potential parameters and benchmark provenance. Validate finite parameters and coordinates and require physical nuclei to lie in the explicitly supplied computational domain; provide useful diagnostics if padding is too small. Do not silently recenter the system or change its geometry.
- Derive N_e = sum(Z_A) − Q from an explicit integer total molecular charge Q (positive for cations, in elementary charge units); neutral is the standard all-electron default. Provide an explicit electron-count override. If both charge and electron count supplied, check consistency or reject mutually exclusive options with an understandable message. Do not silently read unrelated atomic charge fields as Q.
- Distinguish total physical nuclear charge, molecular charge, explicitly treated electron count, and any extra Gaussian source charges. Additional external sources never silently change the electron count. An explicit reduced count is not a validated frozen-core model. If the count is deliberately not the all-electron count, label the calculation accordingly.
- Route one-electron calculations to the existing one-electron Schrödinger path; route positive even N_e closed-shell jobs through RHF with N_e/2 spatial occupied orbitals. Odd multi-electron systems are unsupported (explicit error). Do not calculate H or H2+ via a doubly occupied RHF determinant. Zero or negative electron counts are not electronic-structure solve requests for this milestone.

### 2.2 User interface and integration

Keep the existing grid-based APIs functional for generic external potentials. Implement a small, composable atomic input layer, not a competing quantum-system hierarchy. Reuse existing grids/states/operators/solver options. The following is an illustrative interface, not a mandate to invent these exact method names or incompatible positional conventions:

```julia
# All names/signatures are illustrative; adapt to HKQM's actual public API.
v = NuclearPotential(system, Harrison(; accuracy=1e-4))
v2 = NuclearPotential(system, Gygi(; a=4.0))
v3 = NuclearPotential(system, GaussianNucleus(; c=0.15u"bohr"))

# Allow scalar default parameters, per-element overrides, per-atom overrides,
# and explicit per-atom lengths; define precedence and reject conflicts.
# The same v can be evaluated independently or passed to the existing LocalPotential.
result = rhf(system; grid=grid, nuclear_potential=v,
             charge=0, initial_orbitals=seeds,
             verbosity=1)
# One-electron solve via the Milestone 2 API with the atomic potential,
# or a new thin convenience method consistent with the existing API.
```

- Separate potential construction/resolution (species, coordinates, parameters, cached radial coefficients) from application on a grid.
- Support one family for a whole system; allow per-element and per-atom parameter overrides, with a documented deterministic rule (atom override > element override > family defaults). A heterogeneous family selection is welcome if straightforward; do not overbuild a parameter framework.
- Make the nuclear attraction potential usable like other static real local external potentials; support composition with existing arbitrary external potentials and signed Gaussian sources. Reuse `LocalPotential` with the exact/lumped projection and correctly evaluate energy using the same operator. Do not introduce a new Green's-function convolution for nuclear smoothing as a requirement.
- A required explicit `grid` is intentional. Permit omission only where an existing low-level API already implies a grid from data; no guessed grid for newly supplied AtomsBase systems.
- Make the potential family and resolved parameters explicit in benchmark runs. If a constructor needs a provisional default, Harrison is a reasonable working choice for continuity; do not designate final default parameters or a default family without evidence from the results/report. Avoid implicit resolution of smoothing based on the grid that changes the mathematical Hamiltonian unnoticed.
- Document the supported charge, occupation, boundary, units and parameter semantics. Keep generic potential-only usage independent of any requirement to construct an AtomsBase system.
- Keep requested verbosity behavior (quiet truly quiet; diagnostics/progress when requested), explicit starting-state override, exact/lumped option, and both M3 RHF strategies. Reuse existing result structures or extend them compatibly with resolved geometry, potential, electron count, and repulsion energy.

### 2.3 Energy and sign conventions

All equations below use atomic units. Let `r_A = norm(r − R_A)`. Electron potential energy from a positive nucleus is negative. The electrostatic scalar potential of a positive charge is positive; these are not the same quantity.

$$
V_{nuc}(\mathbf r)=\sum_A V_{Z_A}(r_A),\qquad
h=-\tfrac12\nabla^2+V_{nuc}+V_{extra}.
$$

Use the same M3 exact/lumped mass metric and consistent weak multiplication/product, Hartree and exchange conventions. For closed-shell orbitals i with occupation 2,

$$
E_{el}=2\sum_i\langle i|h|i\rangle+
\sum_{ij}(2J_{ij}-K_{ij}),
\qquad
E_{tot}=E_{el}+E_{nn}.
$$

Here J_ij and K_ij are the ordinary positive-kernel Coulomb and exchange integrals, not the already spin-weighted energy terms. Preserve the existing M3 definitions; if fields use other conventions, map them explicitly in reporting. Nuclear repulsion is

$$
E_{nn}=\sum_{A<B}\frac{Z_AZ_B}{|\mathbf R_A-\mathbf R_B|}.
$$

It is zero for a single physical nucleus. The smoothing is numerical regularization of electron attraction, not a claim that the nuclei' physical charge profiles have been changed. Continue using the **point** physical nuclear repulsion in all comparisons; no Gaussian self-energy, no regularization of nuclear–nuclear separation. For extra external Gaussian sources report their contributions to the electron external-potential term separately if practical; do not add source self-energies or extra classical source interactions without explicit definition. Do not double-count E_nn in SCF or output. For one electron E_el is the ground-state eigenvalue (with no electron–electron term), and total energy includes the same E_nn.

Test analytical signs, energies, pair counting, units and translation invariance of E_nn. Example: H2 or H2+ at R=1.4 bohr has E_nn=1/1.4 hartree. For fixed-geometry comparisons report both electronic and total energies.

## 3. Nuclear potential implementations

Use a common radial-evaluation interface and common multi-center wrapper. Radial evaluation must be finite at zero, well-behaved near zero and correctly approach −Z/r at large r. Test the formulas independently of the grid and electronic solver.

Use numerical types derived from data and parameters, not unconditional Float64 arrays/constants or Float64 conversion in point evaluation. Support Float32 and Float64 for the supported electronic calculation paths. Respect the existing higher-precision/complex/dual-number architecture for reusable potential functions and local-operator application where meaningful (coordinates and nuclear parameters are real; orbital coefficients may be complex). Preserve/promote types deliberately and document restrictions of existing eigensolvers and special functions. Test BigFloat or an independent high-precision evaluation where practical and dual-number evaluation of spatial coordinates away from and exactly at a center when supported. AD through the parameter root solver or full converged electronic calculation is not required.

Implement small-argument evaluation in terms of squared displacement/radius rather than blindly differentiating sqrt at r=0 or adding a fixed epsilon to r. Introduce stable series and analytical limits for all apparent divisions by r; choose/test small-argument thresholds with appropriate type precision. Make the limit continuous with the ordinary expression. At a center, the gradient of its own smooth radial potential is zero, not NaN, even though the total multi-center potential need not have zero gradient there.

### 3.1 Harrison smoothed Coulomb potential (required)

Use the original smoothed nuclear-attraction model of Harrison et al. [1,2]. With c>0 in bohr and x=r/c,

$$
V_Z(r;c)=-\frac{Z}{c}u(x),
\qquad
u(x)=\frac{\operatorname{erf}(x)}{x}
+\frac{e^{-x^2}+16e^{-4x^2}}{3\sqrt\pi}.
$$

The dimensionless center limit is $u(0)=23/(3\sqrt\pi)$. For the erf ratio use the even expansion

$$
\operatorname{erf}(x)/x =
\frac{2}{\sqrt\pi}
\sum_{k=0}^{\infty}\frac{(-1)^k x^{2k}}{k!(2k+1)}.
$$

The first three radial error moments of the original smoothing vanish:

$$
\int_0^\infty x^{2+n}\big[u(x)-1/x\big]dx=0,
\qquad n=0,1,2.
$$

For a numerically stable independent moment check, replace erf(x)−1 by −erfc(x) in the difference. These identities are important and distinguish this potential from the simple Gaussian model.

Provide direct user control of c, plus an empirical Harrison energy-smoothing parameter mode. In atomic units the original scaling for an individual nucleus is approximately

$$
\epsilon_A \simeq 0.00435 Z_A^5 c_A^3,
\qquad
c_A=\left(\frac{\epsilon_A}{0.00435 Z_A^5}\right)^{1/3}.
$$

This is a literature-motivated empirical regularization scale, **not an error guarantee for HKQM**. If offering a system-wide tolerance, document allocation of the target over nuclei (e.g. epsilon_A = epsilon_total / N_atoms, which reproduces the homonuclear scaling). Distinguish such an option clearly from a per-atom target. Always retain an explicit-width mode allowing exact reproduction of an older smoothing length. Do not turn a requested solver tolerance into an implicit smoothing tolerance. Record the actual c_A for every calculation. Parameter choices must be positive, finite and mutually consistent.

#### Legacy implementation migration

The merged code should be audited. Earlier inspection identified `nuclear_potential_harrison_approximation` in `src/submodules/QuantumSystem/utils.jl` and Harrison-related code in `src/nuclearpotential.jl`. Those versions appeared to use `cbrt(0.00435 * precision / Z^5)` rather than division by 0.00435, and at least one path had an electron-charge/sign inconsistency with the default negative electron charge. A fixed small offset was added to r. Verify these observations against the actual checkout rather than assuming the paths are unchanged.

- Implement the published expression with correct attractive sign and no artificial distance offset.
- **Remove obsolete legacy Harrison methods if they have no test coverage and no needed supported call sites.** This is the maintainer's explicit preference. Inspect tests, exports, examples and dependencies first.
- Where tested/supported call sites remain, migrate them to the new implementation (or retain a minimal compatibility wrapper where necessary). There must be a single source of truth for the radial formula, sign and parameter semantics. Do not break unrelated legacy methods (e.g. magnetic operators or Gaussian tensor types) through an indiscriminate removal of the entire file.
- Document behavioral corrections, deleted public names if any, and how to reproduce a historical width explicitly. Do not recreate the erroneous sign as a supported physics mode or silently present the old and new width rules as identical.
- The inverse-r part is representable as a Gaussian integral, erf(r/c)/r = (2/sqrt(pi)) integral from 0 to 1/c of exp(−t^2 r^2) dt. This may be useful for later specialized separable evaluation. It is not a requirement to implement a new nuclear-potential integration engine now.

### 3.2 Gygi analytic norm-conserving nuclear potential (required)

Implement Gygi's 2023 ANC potential [3], including the refined determination of its coefficient in Lehtola's study [4]. Unlike a simple replacement of 1/r by an erf ratio, it is constructed from a smooth positive hydrogenic 1s orbital with a prescribed ground-state energy and correct long-range amplitude.

Use a consistent signed-log convention. For dimensionless x=Zr (where r is in bohr), define

$$
h(x)=-x\operatorname{erf}(ax)+b\exp(-a^2x^2),
\qquad
\phi_1(x)=\frac{\exp(h(x))}{\sqrt\pi}.
$$

The regularization parameter a is positive; b=b(a) is set by the normalization, not independently fitted:

$$
4\int_0^\infty x^2\exp(2h(x))dx=1.
$$

**Sign convention warning:** with exp(h) and h as defined here, b is NEGATIVE. The reference hydrogenic norm for b=0 is larger than one, because x erf(ax) < x at finite x>0. Some presentations of the literature use exp(−h) with a positive coefficient and corresponding opposite derivatives; do not mix the conventions. Check norm numerically, not just against a table. The following values (calculated independently by radial quadrature and a bracketed root solve for this signed-log convention) provide smoke-test references; do not use rounded constants in place of solving the normalization:

| a | b in exp(h) convention |
|---:|---:|
| 1 | −0.3644229386003 |
| 2 | −0.1965341894148 |
| 4 | −0.1020055863243 |
| 6 | −0.0688425627335 |
| 8 | −0.0519470284096 |

The inverted Schrödinger equation gives

$$
V_1(x)=-\tfrac12+\frac{h'(x)}{x}
+\tfrac12\big(h''(x)+h'(x)^2\big).
$$

Set $B=a^2b+a/\sqrt\pi$ and $g=\exp(-a^2x^2)$. The derivatives are

$$
h'(x)=-\operatorname{erf}(ax)-2Bxg,
$$

$$
h''(x)=\big[-2a^2b-4a/\sqrt\pi+4a^2Bx^2\big]g.
$$

Evaluate h'/x at zero from the erf ratio; h'(0)=0. Thus

$$
V_1(0)=-\tfrac12-3a^2b-6a/\sqrt\pi,
\quad
V_Z(r)=Z^2V_1(Zr),
\quad
\phi_Z(r)=Z^{3/2}\phi_1(Zr).
$$

The far-field limit is −Z/r. Avoid cancellation of the constant −1/2 against h'^2/2 at large x (e.g. use δ=1+h'=erfc(ax)−2Bxg and (h'^2−1)/2=−δ+δ^2/2 in the tail). Use stable even expressions/series at the nucleus and ensure very large arguments do not create Inf*0 artifacts. Use type-aware constants.

For H and any one electron with charge Z, the continuum ground-state eigenvalue is exactly −Z^2/2 for any finite positive a, with analytic smooth orbital above. This provides a powerful independent same-Hamiltonian numerical accuracy test; finite-domain, FE, quadrature and solver errors still exist. Exact 1s eigenvalues do **not** make excited states, orbital shapes, molecular or HF energies exactly Coulombic. Do not use the exact eigenvalue to justify skipping grid convergence or the Coulomb-limit study.

#### Normalization setup

- Compute b(a) once during construction or parameter resolution, reuse for all centers with the same a and compatible precision. No quadrature/root solve inside point evaluation, grid loops or SCF.
- Use reliable radial quadrature on [0,∞) (transformed finite range or controlled tails) plus a bracketed monotone root solver, with appropriate tolerance. Validate against independent higher-accuracy integration. Follow Lehtola's refined calculation rather than relying on the original low-precision tables.
- For large a the difference from the Coulomb orbital becomes small. A robust alternative residual avoids subtracting two nearly equal total norms:
  
  $$
  F(b)=4\int_0^\infty x^2 e^{-2x}
  \operatorname{expm1}\big(2[x\operatorname{erfc}(ax)+b e^{-a^2x^2}]\big)\,dx.
  $$
  
  Solve F(b)=0. Ensure the quadrature resolves the region x ~ 1/a; rescale the integration variable if useful. Detect unsupported/extreme parameters and failed normalization rather than silently accepting a bad coefficient. Verify normalization and roots in FP64 for the studied range (at least a=1,2,4,6,8), and appropriately for FP32.
- For high Z the physical smoothing length is approximately 1/(a Z) bohr. Log a, b and this length, not just a. The dimensionless a is not a direct width; increasing a sharpens the potential.
- Benchmark a values such as 2, 4, 6, 8, and extend to smaller/larger values when useful and numerically resolvable. Lehtola [4] motivates these ranges and shows why orbital energies, shapes, and total energies need separate comparison. Nonmonotonic error cancellation is possible; do not choose a value based only on one accidental minimum.

### 3.3 Gaussian-smoothed nuclei and independent signed Gaussian sources (required)

For a source centered at R of total signed charge q in elementary-charge units and width c>0, define α=1/c^2 (in inverse bohr squared). The normalized charge distribution and electron potential energy are

$$
\rho_q(\mathbf r)=q(\alpha/\pi)^{3/2}
\exp(-\alpha|\mathbf r-\mathbf R|^2),
\qquad
V_q(r)=-q\frac{\operatorname{erf}(r/c)}{r}.
$$

At the center $V_q(0)=-2q/(\sqrt\pi c)$; long range $V_q\to -q/r$. Provide an explicit width convention. If exponent or standard deviation is accepted, perform/document the conversion (do not confuse c with a Gaussian standard deviation). The nucleus model uses q=Z. The simple erf ratio has no Harrison-style cancellation of radial error moments; expect different systematic regularization errors.

Provide a reusable signed Gaussian source specification, e.g. center, signed q and c, and a sum/composition of these sources with the atomic potential and other local fields. It must not be restricted to atomic centers. Use arbitrary signed charge and allow multiple widths/centers; a negative q represents negative charge density so its electron potential is repulsive. A neutral source q=0 contributes zero. Avoid coupling q to occupied-orbital count. Conventions for signed electric charge and electron density number must be explicit.

Test normalization (if exposing a charge-density evaluator), limits, superposition, translations, sign reversal, off-nucleus source position, multiple sources on one center, and numerical operator application. Test nucleus-model equivalence to a positive Gaussian source of equal Z and width.

Motivation: future magnetic-current calculations may use explicitly treated valence or pi electrons, with omitted electron density approximated by static Gaussian charge sources at atomic or other centers. For benzene the eventual pi-only model would explicitly treat six pi electrons, not all 42 electrons (nor all 30 valence electrons). This milestone only supplies electrostatic primitives and an explicit electron-count interface. Do not present Gaussian screening as a complete frozen-core approximation: exchange, Pauli orthogonality, core relaxation/response, diamagnetic and paramagnetic contributions of omitted electrons, and effective-Hamiltonian fitting are not accounted for. No benzene pi-only validation is required.

### 3.4 Local-potential discretization and numerical checks

Follow the exact and lumped local-potential conventions established in M2/M3. Exact mass is the primary benchmark; retain the selectable lumped path. A callable V(r) generally is **not** a polynomial field of the basis degree. For exact local multiplication evaluate V at the selected extended quadrature points and form the Galerkin load directly when possible; do not quietly sample it at Lobatto nodes then call the interpolant an exact representation of V. If offering preprojected/discrete potentials, label that alternative and characterize interpolation error. Exact mass means exact mass metric, not exact quadrature of arbitrary potentials.

Distinguish the following independent accuracy controls:
- nodal and FE representation of orbitals;
- local-potential integration quadrature/order;
- represented field product projection quadrature;
- Poisson/Helmholtz Green's quadrature and tail policy;
- SCF/eigen-residual tolerances;
- smoothed versus point potential model.

Reuse existing separable tensor/grid/element-local projection infrastructure and workspaces. Avoid dense global 3D operator matrices, large materialized auxiliary grids on routine runs, redundant quadrature of static data, or changing the M1–3 kernel defaults without reason. Small explicit matrices/reference quadratures are fine in tests. No broad performance tuning is required; report construction/setup cost and any observed memory issues.

Verify metric Hermiticity, converged matrix elements against direct independent high-order quadrature, exact/lumped internal consistency, and agreement between multi-center and separately summed operator actions. Include a deliberately under-resolved narrow potential in an accuracy study to demonstrate that simply raising local quadrature may not fix insufficient orbital basis resolution.

## 4. Starting orbitals: atom-centered Gaussians

Use the maintainer's previous practical approach: sample/project simple atom-centered Gaussian functions to construct initial orbitals. Provide a small reusable tool or documented helper suited to benchmark systems, not a universal orbital-guess engine. User-supplied initial states remain fully supported.

A useful building block is a Cartesian Gaussian

$$
g_{A,\alpha,\ell}(\mathbf r)=
(x-X_A)^{\ell_x}(y-Y_A)^{\ell_y}(z-Z_A^{coord})^{\ell_z}
\exp(-\alpha|\mathbf r-\mathbf R_A|^2),
$$

where the coordinate denoted Z_A^{coord} is not nuclear charge. α>0 in inverse bohr squared. Support at least s and p functions and multiple radial exponents per center. Exponents are deterministic inputs; provide a small documented example table or scale as suitable. Charge-sensitive exponent scales may be useful, but they are a numerical initial guess, not a physical approximation of the final density. Do not confuse orbital Gaussian exponents with nuclear-potential smoothing widths.

- Produce the required set of linearly independent trial functions on the given grid. Orthonormalize in the correct exact or lumped metric using the existing stable machinery; detect rank loss rather than divide by a near-zero norm. Make input order and any seed reproducible.
- Use 1s-like functions for H, He+, He and Li+; two radial s functions for Be (orthogonalized so 2s-like radial structure can form). Ne needs independent 1s/2s-like s functions and the entire three-component p block. Do not initialize all occupied orbitals to identical centered s functions. For molecules use suitable combinations of atom-centered s and, for O, p functions; include bonding combinations and independent core and valence seeds. Save the actual center/exponent/angular configuration of benchmark guesses.
- Where practical, compare (A) directly initialized RHF from Gaussian seeds and (B) the existing M2 noninteracting solver seeded with Gaussian functions, followed by RHF. Keep guesses and physical model consistent across grid sweeps. Record setup/iteration cost, residual convergence, failure and whether final occupied densities/energies agree.
- Retain the prior noninteracting initialization option and its existing semantics. Do not require Psi4 orbitals, a new Gaussian-basis integral engine, imported wavefunctions or random search as a condition of running the atomic solver.
- The Green's-function method may retain the symmetry of its trial state, particularly in spherical potentials; an incomplete angular block can fail to access a lower state. Use deterministic adequate trial blocks and monitor the occupied orbital spectrum and residuals. Convergence of one starting block is not proof of the global HF minimum; compare to the reference state. General initial-state reliability and symmetry research are deliberately deferred.

## 5. Electronic-structure calculations and solver controls

Use the M2 bound-state Schrödinger solver for one electron and M3 closed-shell RHF for even occupied electron counts. Extend the existing interface with atomic/molecular inputs instead of changing the underlying physics. Preserve M2/M3 sign conventions, kernel normalization, occupied-state convergence and metric orthonormalization.

- Use the exact mass metric and direct nonlinear orbital-residual SCF strategy (current primary working choices from M3; confirm actual option names, e.g. `:orbital_residual`) for main characterization.
- Retain nested SCF/fixed Fock eigensolve as a selectable alternative. Do selected matched comparisons (e.g. He, H2 and one multi-shell atom where practical) and selected exact-versus-lumped comparisons. They must use the same physical parameters/grid and sufficiently converged solver settings. Do not reopen a full M3 algorithm-comparison project.
- Expose existing iterations, convergence tolerances/residuals, damping/mixing, initialization/shift options and verbosity controls through thin convenience functions. No arbitrary constant potential shifts introduced as a workaround for the Helmholtz method; retain the validated M2 negative-preconditioner-shift convention, including treatment of positive intermediate Ritz values if that is already supported. Use sensible preconditioning parameters for deep core states and document them. If solver failure on a real nucleus cannot be repaired without major research, report it.
- Treat the numerical Hamiltonian consistently in every residual, expectation and energy term. Do not force arbitrary eigenvalue targets or print literature energies instead of calculated energies. Monitor occupied subspace stability, residual, density/mass normalization, energy convergence and final bound states.
- Ensure one-electron results contain no spurious self-repulsion or double occupation. Compare against analytic one-electron results when possible.
- Keep an explicit convergence status, failure reason, iteration count and final residual(s). When runs are unconverged label energies as such and exclude them from validated accuracy thresholds. Keep the failed rows in benchmark data.
- Preserve support for FP32 and FP64 solver paths from M1–3; run representative FP32 tests/benchmarks at a precision-appropriate accuracy, and primary accuracy characterization in FP64. Avoid changing default precision or introducing a global conversion to FP64.
- For calculation boxes, retain M2/M3 outer-boundary and free-space Green's conventions. Do not silently introduce hard-wall boundary conditions. Analyze finite-box truncation by padding and boundary-near probability/orbital amplitude, not only by energy.

## 6. Validation systems and independent comparisons

### 6.1 Fixed test cases

Use documented isolated geometries and electronic configurations. The table defines the planned progression (not an instruction to run an exhaustive expensive Cartesian product of every case and option).

| System | Physical charge | Explicit electrons | Electronic method | Main purpose |
|---|---:|---:|---|---|
| H | 0 | 1 | Schrödinger | analytic point Coulomb and same-Gygi references; grid/smoothing convergence |
| He+ | +1 | 1 | Schrödinger | Z scaling; exact hydrogenic/ANC energy and orbital |
| He | 0 | 2 | RHF | simplest interacting shell; high-accuracy atomic reference; full potential/grid studies |
| Li+ | +1 | 2 | RHF | larger Z, compact orbital, charge handling |
| Be | 0 | 4 | RHF | two radial s shells; initial-state/orthogonality check |
| Ne | 0 | 10 | RHF | 1s, 2s and complete 2p block; core/valence and strong Z dependence |
| H2+ | +1 | 1 | Schrödinger | multicenter one-electron, nuclear repulsion |
| H2 | 0 | 2 | RHF | simplest molecule, historical comparisons, nuclear placement/box |
| HeH+ | +1 | 2 | RHF | heteronuclear molecule, Z and charge handling |
| H2O | 0 | 10 | RHF | modest polyatomic noncollinear geometry, oxygen core and molecular valence |

For central atoms initially place the nucleus at (0,0,0). For diatomics use symmetric positions along the z axis with fixed separation. H2/H2+ can use R=1.4 bohr; choose and document a fixed HeH+ separation (e.g. R=1.46 bohr, no geometry optimization). Choose and document one fixed water geometry (e.g. O at origin, O–H bond lengths 0.9572 Å, H–O–H angle 104.52°, placed in xz plane). Convert and save exact input coordinates in bohr; all programs must use the same geometry rather than their own optimized structure.

Include translations relative to the element grid at fixed physical geometry: nuclei at Lobatto node/element boundary and at a non-node/interior position, e.g. shift by a noncommensurate fraction of a local element. Also at least one test translating the entire box and system together (coordinate invariance). A small molecular rotation test is useful if affordable but not a general symmetry project. The finite box must remain adequate for comparisons of placement. Report shifts and boundary clearances.

Priority:
1. Small deterministic unit and integration checks in standard Julia tests, especially H, He+, He and H2-related paths. All three potential families tested.
2. Actual end-to-end single-atom and molecular solutions for the reference systems. H/He+ and He/H2 are core required successful calculations; Li+, Be, Ne, H2+, HeH+ and water extend the characterization. Attempt these systems with tractable configurations, prioritizing multi-shell Be/Ne for atomic grid data. Record if a specific case is beyond the available computational budget or blocked by solver behavior. A smoke-test of potential construction alone is not a successful electronic-structure calculation.
3. Systematic sweeps on representative H, He, Ne (as resources allow), and useful selected comparisons on Be and H2; water and remaining systems receive targeted rather than exhaustive sweeps. If Ne is prohibitively difficult, retain the attempted data and perform a deeper sweep on Be or Li+ rather than use only H.

### 6.2 Analytical and same-Hamiltonian references

For hydrogenic atoms H and He+, point Coulomb analytical data:

$$
E_{1s}=-Z^2/2,\qquad
\psi^{point}_{1s}(r)=(Z^3/\pi)^{1/2} e^{-Zr}.
$$

Gygi provides the analytical 1s orbital in Section 3.2 and the same exact energy for finite a, without the Coulomb cusp. Check its same-Hamiltonian orbital accuracy using overlap, norm, radial profile and density as well as eigenvalue. The point orbital is a different target; explicitly label point-orbital shape differences due to smoothing.

For Harrison and Gaussian H/He+, the regularized energies differ from −Z^2/2. If practical, calculate independent converged radial Schrödinger references for a handful of fixed c using a well-tested independent high-order radial numerical method, with domain/discretization convergence documented. Do not use the same HKQM 3D solver as independent reference. This is optional extra validation, not a requirement to build a full radial HF code. Without same-Hamiltonian reference, report errors/changes relative to a refined HKQM calculation at identical potential parameters as internal numerical evidence only.

Compare selected local-potential matrix elements and expectations with independent quadrature, including the origin and translated centers. Test smooth orbital gradient near the center and shape differences from the Coulomb cusp. One-electron closed-form comparisons are not subject to Psi4 basis uncertainty.

### 6.3 Independent Psi4 calculations (required comparison)

Use Psi4 to compute conventional all-electron point-Coulomb HF electronic-structure references for the same physical geometries, charge and occupations. Make a standalone script (Python environment), reference data and exact instructions for reproducing it. Use the actual installed Psi4 API and document version. Psi4 is a benchmark/reference dependency only; do not make Python, Psi4, network access, or a computational chemistry package part of standard HKQM library loading or routine Julia CI.

Recommended protocol:

- Explicitly specify units bohr, fixed geometry, charge and appropriate multiplicity, disable orientation/center-of-mass changes when comparing spatial fields, and use C1/no symmetry for simple cross-code parity if convenient. Never let geometry optimization or code-specific coordinates change the comparison. Retain the supplied geometry in output; check nuclear repulsion as a cross-code geometry check.
- Use RHF for even-electron singlets; for one electron use analytical reference and optionally a one-electron Psi4 UHF/ROHF calculation (especially H2+) with the correct doublet and verified absence of self-interaction. No UHF implementation in HKQM.
- Use conventional full Coulomb/exchange integral evaluation (e.g. supported `scf_type=pk`/direct) with tight integral screening and tight convergence (energy and density/residual near 1e-10 as appropriate; verify actual convergence and options). Avoid density-fitting/auxiliary basis error in reference values unless explicitly characterized. All-electron bases, no ECP.
- Do a basis convergence sequence, initially cc-pVTZ, cc-pVQZ and cc-pV5Z where available; use larger or suitable diffuse (augmented), core-valence/tight-function and/or uncontracted bases as needed and practical. Record basis names, contraction, number of functions and successive energy differences. For atoms and short molecules high-accuracy energies should be attainable; quantify actual convergence rather than assert the largest basis equals CBS. If performing HF CBS extrapolation, describe model and uncertainty, retain raw finite-basis data. Match point-nucleus references even when HKQM is smooth.
- Record total energy, point nuclear repulsion, electronic energy, kinetic energy, nuclear attraction, Coulomb and exchange components when available from Psi4 with compatible definitions (or compute directly from the wavefunction and integral matrices). Check summation and factor-of-two conventions; include external potential separately where present.
- Record occupied orbital energies, dipole (same origin/units/charge convention, where useful), and selected orbital/density data if feasible. For comparison of densities evaluate reference wavefunction on common physical sample points or independently converged integrals; confirm coordinate frame and orbital normalization. Do not compare grid array indices against AO coefficients.
- Use the reference energies as independently generated benchmarks, not values hardcoded into solver outputs. Record raw or compact machine-readable results with geometry, method, basis, settings, reference source, units, code version and convergence. Store enough information for reruns, not large wavefunction/checkpoint files unless necessary.
- At minimum obtain a useful set including He and H2 and a multi-shell atom, plus other feasible planned systems. If Psi4 cannot be installed or invoked despite reasonable attempts, deliver reproducible runnable reference scripts, report the exact blocker, and use verified literature values/analytic references where available. Do not invent results or claim external execution when only a script exists. Mark missing comparisons explicitly for review.

Standard Psi4 point-nucleus HF values are not same-model numerical references to a regularized-potential Hamiltonian. This distinction is essential (Section 7).

### 6.4 Selected HelFEM/HeLFEM literature reference values

Use S. Lehtola's published high-precision finite-element study of Gygi potentials [4], and its supporting information, as an independent same-regularization reference where applicable.

- Prioritize He, Be and/or Ne. It is not necessary to obtain HelFEM references for all atoms, ions and molecules. No requirement to install or run HelFEM or integrate it as a dependency.
- Select matched HF (not DFT, not correlated, not relativistic) results with the same Z, electron count, and a; use exact point-nucleus HF references and same-a regularized orbital energies, total energies / energy differences, radial-density maxima or shapes as available. Check which values exist in tables, supporting information or text before defining comparisons. Literature plots may support qualitative trends; do not extract imprecise plot points and advertise microhartree agreement.
- Note literature sign convention for b; normalization and same-potential formula must agree. Record source DOI, section/table/page, value, units, reported precision, and whether it is an absolute energy, a difference, an orbital energy or a density quantity. Record if a published datum is rounded; compare at its actual precision. Where exact matching numbers are unavailable, say so and choose a different available datum or report a qualitative trend. Use a small curated machine-readable set of citations/values.
- Explicitly discuss Lehtola's finding that orbital properties can converge much faster than total energies and that regularization error can be nonmonotone [4]. Do not require the HKQM 3D basis to reach the extreme precision of the literature radial atomic calculations in every test. Use the reference to measure achievable accuracy and identify limitations.

### 6.5 Comparison with prior Harrison calculations

Harrison is required to maintain continuity with past results. Review existing repo inputs/results, earlier Helsinki/DAGE-style numerical HF work and [1,2,5] for matching geometries, smoothing c, charge, model, method, total-energy convention and numerical accuracy.

- Where historical settings and values are available, reproduce at the same explicit smoothing lengths and geometries. H2 is a useful first case (Yanai et al. discuss the R=1.4 bohr case, including c=0.26 bohr); consider H2O if data match.
- Be careful about previous erroneous width rules or sign conventions in software; comparison must use the intended physical potential and the documented numerical width, with discrepancies described. Preserve no unsupported legacy implementation simply to maintain an unverified number.
- If the exact prior settings or value cannot be verified, do not claim reproduction. Report differences relative to reliable independent results and use historical work to contextualize convergence. The purpose is to understand continuity and potential differences, not reproduce all historical publications.

## 7. Grid convergence and regularization characterization

This is a scientific milestone, not merely an API change. Produce data that will allow a later milestone to implement a reliable default-grid generator for a given physical system. Leave grid choice explicit now. We want to estimate which combinations of box extent, FE resolution/order and smoothing parameters actually achieve target accuracy for given atoms, molecules and observables.

### 7.1 Separate error sources

For an observable such as total energy, when same-model independent values exist, use

$$
\begin{aligned}
\Delta E_{num}(\lambda) &=
 E^{HKQM}(g,\lambda)-E^{ref}_{smooth}(\lambda),\\
\Delta E_{reg}(\lambda) &=
 E^{ref}_{smooth}(\lambda)-E^{ref}_{point},\\
\Delta E_{combined}(g,\lambda) &=
 E^{HKQM}(g,\lambda)-E^{ref}_{point}.
\end{aligned}
$$

Here g is the full grid, numerical quadrature and solver configuration and λ is c or a (possibly per atom). For the same fixed observable and consistent reference, combined difference equals numerical + regularization difference; the point reference may itself have basis uncertainty. Report signed and absolute deviations with reference provenance. When only a conventional basis-set Psi4 reference exists it is **combined error plus reference uncertainty**. Do not attribute it exclusively to grid or potential.

For same-model grid changes, compare to the best refined HKQM configuration at fixed physical parameters and label this as a numerical self-convergence indicator, not independent exact truth. Refine box, FE resolution, local and kernel quadratures and residual separately. Never let the smoothing length depend implicitly on the grid in a fixed-model convergence experiment. If the best-case reference is not converged, state that. Beware cancellation between regularization and discretization errors; a fortuitously good total number is not adequate evidence. Record errors in orbital and density quantities and robustness under shifts, not just energies.

### 7.2 Factors to vary

Vary these factors independently with the others held fixed or sufficiently converged:

1. **Domain extent:** bounding box and padding from outermost nuclei. Increase size with local element size/order near nuclei held constant insofar as the existing grid permits (not simply rescaling the entire fixed-resolution box). For isolated atoms test several half-lengths; for molecules extend padding in all axes. Check tail/boundary-near probabilities.
2. **Element size and count:** vary h at fixed domain/physical parameters and order (at least three useful resolution levels for principal sweeps). Use actual supported uniform and any already-supported tensor-product nonuniform element spacing; no new adaptive grid required. If a global uniform grid becomes too costly, document the limitation rather than pretend local resolution can be achieved cheaply.
3. **Polynomial degree / nodal order:** vary p at fixed element boundaries and physical parameters when possible, using the established distinction between polynomial degree and number of nodes. Include multiple useful orders (e.g. p in 4, 6, 8, 12, 16 where supported/affordable; increase further only if existing interval integration supports it accurately). Report actual node counts, unique degrees of freedom and continuity rules. Consider matched-cost h/p tradeoffs; high degree is not automatically better.
4. **Nuclear smoothing:** Harrison and Gaussian c including physically comparable dimensionless Zc/a0, Gygi a values with effective length ~a0/(aZ). For H and He initially explore c (bohr) such as 0.05, 0.1, 0.2, 0.4 scaled by 1/Z (and useful empirical Harrison widths), then refine or extend as resolvable. Include broader easier models and narrower difficult models, with actual c recorded. Gygi a=2,4,6,8 is a useful initial sweep; more values only where resolution supports meaningful results. Compare families with both comparable length and comparable achieved error; equal widths do not guarantee equal accuracy. Include explicit historical c values where relevant.
5. **Relative nuclear placement:** centered at an interior node, element interface, and displaced off-node; log distances, nearby spacings and translation relative to element coordinates. Use enough box padding to separate finite-boundary shifts from nodal placement.
6. **Local-potential quadrature:** hold grid/physical potential fixed, refine independently of represented-field products and kernel quadrature. Test more than the standard rule where a narrow smooth potential varies strongly within an element. Record exact quadrature family/order, per element if heterogeneous, and whether potential was directly evaluated or interpolated.
7. **Green's integration and SCF tolerance:** retain M1–3 tested defaults (check actual current settings), assess sensitivity at representative configurations and tighten where the error is relevant. Independent controls for Poisson/Helmholtz integration, tail policy, and SCF/eigen-residual. Do not waste the fullest kernel sweep at every physical configuration. If convergence stalls, distinguish discretization, quadrature and iteration errors.
8. **Exact versus lumped metric and solver option:** matched subset only (Section 5). Include FP32/64 spot checks where meaningful and use FP64 for primary characterization.

Use the actual existing APIs, and keep grid generation/loading explicit in each benchmark input. Changes to h/p/extent must be reconstructible exactly from data, not just "fine grid." In a tensor product basis anisotropy matters; report axes separately and nucleus-local statistics, not only total points.

### 7.3 Practical staged experiment design

Do not multiply all parameter counts into a massive Cartesian sweep. Use staged and incremental design with a time/memory budget. Example sequence:

- **Stage A: inexpensive radial and local-operator tests** for all families, parameter and Z values to identify reasonable stable parameter ranges. Do independent quadrature and one-electron analytic checks. Screen obviously unsupported extremes here.
- **Stage B: fixed-smoothing grid convergence** on H and He using moderate c/a. At least three h or p levels with domain and smoothing fixed; separate p comparison. Use local quadrature convergence at selected points and box enlargement at sufficiently resolved basis. Repeat sufficient levels for each family to characterize its numerical behavior rather than only testing values once.
- **Stage C: regularization convergence** on adequate grids for H, He and a multi-shell atom (Ne preferred). Compare to point and same-potential references where possible. If a new c/a requires more basis resolution, reconverge at that parameter or mark it unresolved. Use several smoothing strengths for each potential in at least representative small cases. Include a comparable-cost comparison between families.
- **Stage D: transfer to molecular and heavier-atom cases.** Target Be/Ne (core p and radial shell effects), H2 (off-center multi-nuclear geometry), and a few H2O or HeH+ configurations. Test representative translated nuclei and exact/lumped or solver comparisons. Extend cases only if resource budget permits; preserve progress incrementally.
- **Stage E: analysis** of lowest tested cost for each target level, identify under-resolved regions, nonmonotone errors, boundary and quadrature floors, and uncertainty. Record negative results and failed configurations, plus suggestions for follow-up tests.

The number choices above are starting suggestions, not hardcoded required settings. Adapt to supported discretization and available hardware. Favor well-controlled convergence series over a great number of isolated poorly converged jobs. If computational resources are limited, reduce breadth but keep successful small cases with meaningful refinement series and attempt the important multi-shell cases. Provide benchmark presets (quick/smoke, representative, and extended/research) or equivalent explicit selection and limits. Save results incrementally and allow resume/re-run of specific configurations. Do not hide costly failed runs or declare a missing experiment successful.

### 7.4 Local resolution descriptors for future grid generation

For every physical nucleus record, per Cartesian axis:
- grid element count and actual neighboring element bounds/sizes, local p and unique node count/order;
- position relative to element and nearest Lobatto node, interface status, neighboring node spacings bracketing the nucleus, spacing in the region on the scale of the smoothing width and nuclear 1s length; define precisely how these stats are computed at a node or boundary;
- distances to outer faces and global bounding box/molecular extent;
- dimensionless resolution measures e.g. $Z\Delta x/a_0$, $Z h/a_0$, and $\Delta x/c$ for Harrison/Gaussian or $aZ\Delta x/a_0$ for Gygi; use meaningful local spacings (not h/p as if Lobatto nodes were uniform). Distinguish the nearest-node distance from the local available resolution. Include both average and worst-axis metrics useful for a future conservative rule.

Also record system descriptors: atomic numbers, nuclear count, Z_max, electron/occupied orbital count, molecular bounding-box dimensions, minimum internuclear distance if any, net charge, potential family and resolved parameters. Track relevant occupied orbital lengths: the most compact core scale ~a0/Z, valence extent, and HOMO energy. When HOMO is negative, record the tail heuristic κ = sqrt(−2 ε_HOMO) in inverse bohr and κ times padding. It is a useful possible descriptor, not a guaranteed bound on tails of interacting/molecular orbitals. Do not estimate basis requirements solely from Z_max or κ; diverse shell structure and multiple centers matter.

Use an independently defined near-boundary layer (e.g. outermost elements, with physical thickness logged) to measure integrated electron density fraction and max orbital/density values, not just values exactly at grid boundary if boundary conditions force zeros.

### 7.5 Accuracy and cost metrics

Record at least the following for successful or attempted calculations as applicable:

- Electronic, nuclear-repulsion and total energy (hartree), kinetic/nuclear attraction/extra potential/Hartree/exchange decomposition using clearly documented spin factors.
- Occupied eigenvalues (including core and HOMO), norm/orthogonality errors in active metric, integrated electron number, final orbital/Fock residuals, energy and density changes and iteration count.
- Absolute and signed deviations from analytical, same-model literature/independent reference, point-Coulomb reference and refined same-model calculation when available (with reference ID and uncertainty). Record both total absolute energy error and, if useful, per-electron absolute error with unambiguous units.
- Orbital and density quality: one-electron overlap (absolute, phase-invariant), relative norm differences after alignment, integrated density error (e.g. L1 and/or L2), and selected radial line/angle-averaged profiles and shell quantities. Use radial sampling and common physical quadrature for comparing different grids. For multi-orbital comparisons use occupied subspace overlap/singular values or density, and handle rotations among degenerate orbitals; arbitrary eigenvector sign or degenerate rotation is not an error. For atomic spherical closed shells, compare total density and p-block agreement, not orientation of individual degenerate p orbitals. Report when no spatial reference exists. Include near-nucleus and valence region diagnostics separately if possible.
- For future magnetic-current work, sample density/orbital gradients using the existing derivative operators and compare to analytic/same-model references where available or against refined grids. At least representative H/He and molecular examples; include density outside core and enough information about the core regularization. Smoothing removes the point-nucleus cusp, so derivative differences there are physical model differences as well as discretization differences. Do not calculate magnetic response just to establish these data.
- Setup plus solve wall clock, preferably per-iteration time and number of iterations, separate initial noninteracting cost, local-potential assembly cost, kernel preparation cost, allocated bytes / peak memory if measurable, hardware, number of threads, numerical type, warmup/JIT treatment, and approximate number of basis degrees of freedom/occupied coefficients. Compare cost only for matched settings and label timing methodology.
- Run status, stop reason, attempted parameter combination and error diagnostic if failed/timed out/skipped. Use missing/null fields rather than replacing missing energies with zero. Keep unconverged values for diagnosis clearly marked.

Use target absolute energy agreement levels 1e-2, 1e-3, 1e-4, 1e-5, 1e-6 hartree as analysis bins, not pass/fail criteria for every physical system. Only include runs with adequately converged solver and credible reference accuracy in threshold summaries. For each family and system show lowest observed grid/cost satisfying each target (or not reached), separating same-Hamiltonian and point-limit agreement. If a reference is less precise than that target, mark unresolved. Give similar density/orbital thresholds with explicitly chosen definitions where data support them. If a good energy masks bad density or changes under translation, flag that. Recommend provisional grids or next trials, not a promised universal generator.

### 7.6 Machine-readable dataset and reproducibility

Use the repository's existing benchmark/results organization if available. Otherwise create a clearly named Milestone 4 directory, e.g. `benchmarks/milestone4/`, and place compact reference/measurement outputs in a suitable tracked results directory. Suggested deliverables (adapt filenames to project conventions):

- system definitions and exact coordinates with charge, electron count, units and geometry IDs;
- reference-generation script/configuration for Psi4; compact reference dataset and curated literature data with DOI/table information;
- callable Julia driver(s) for potential tests, single-case accuracy and configurable convergence studies;
- a long-format CSV or JSON/JSONL dataset with one record per attempted run and meaningful references to configuration/reference IDs; optional separate tables for nuclei, orbital-level observations and sample radial profiles;
- schema/readme with units, definitions, nullable fields, method/version, git revision, platform and benchmark invocation. Preserve exact grid structure (axis element boundaries/orders or equivalent reproducible description), quadrature and resolved potential parameters rather than only aggregate metrics;
- a summary script to generate tables and plots from the dataset (energy error vs basis cost/order/spacing, smoothing trends by family and atom, placement differences, etc.), and a Markdown results report.

Minimum structured fields (illustrative, can normalize to tables):
```text
run_id, system_id, geometry_id, atomic_numbers, coordinates_bohr,
physical_charge, electron_count, method, occupied_count,
potential_family, requested_parameters, resolved_per_atom_parameters,
external_sources, initialization_id, solver_strategy, numeric_type,
mass_metric, grid_id, axis_bounds, element_boundaries, polynomial_degrees,
unique_dof, local_quadrature, density_projection_quadrature,
green_kernel_settings, tail_policy, tolerances, solver_shift_settings,
local_resolution_descriptors, boundary_diagnostics, iteration_count,
status, failure_reason, E_el, E_nn, E_total, energy_components,
occupied_energies, residual_metrics, density_metrics,
reference_ids, deviation_metrics, timings, memory_metrics,
julia_version, dependency_versions, hardware, git_commit
```

Fields with lists/maps may live in JSON/config tables keyed by IDs. No unrecorded implicit defaults changing from case to case. If identical experiments are repeated record replicate identifiers and whether timings include compilation. Retain enough precision to analyze microhartree differences when genuinely achieved. Use fixed seeds and deterministic settings where feasible.

The future grid generator should be able to consume these data without reparsing prose or reconstructing undocumented settings. Include a table mapping Z/length/observable/accuracy to lowest observed adequate configurations as a starting point for the next milestone; no universal fitted rule is required now.

## 8. Required tests

Add tests following current project's style and cost budget. Keep routine CI deterministic and reasonably fast; move expensive sweeps and external comparisons to an optional benchmark path. Existing M1–3 tests must continue passing. Prefer independent expectations and explicit tolerances appropriate to the numerical type, different from aspirational scientific target values.

### 8.1 Potential and input unit tests

- AtomsBase access through public interface; different species, positions and units (same geometry in bohr and Å); ideally a second compatible system type or mock minimal interface. Rejected periodic systems, invalid/unsupported counts, invalid parameters, out-of-domain or coincident nuclei.
- Electron count/charge routing H vs He+ vs He vs H2+ vs H2; error for unsupported odd-electron multi-electron molecule. Extra Gaussian charge does not alter count.
- Harrison exact center/near-center/large distance values, correct attractive sign, empirical c scaling and explicit widths, vanishing three radial error moments (independent quadrature); test migration/removal of erroneous paths and needed wrappers.
- Gygi normalization coefficient sign/magnitude and norm at multiple a, finite origin, smooth derivative and stable tails; Z scaling and analytically reconstructed one-electron equation. Independent checks of derivative formulas and b values from quadrature. Check positivity and normalization of the analytic 1s orbital. Test fail-fast invalid a and root-solver tolerance/failure handling.
- Gaussian q normalization (when exposing density), center/tail, width/exponent conversion, attraction/repulsion, zero and signed multi-source superposition; off-atom positions and arbitrary composition.
- Numerical type inference/promotion, FP32 evaluation and representative FP64/BigFloat comparisons; finite evaluation and position derivatives at r=0 using stable squared-radius expressions where supported. Complex orbital coefficients with real potential where existing architecture permits.
- Point nuclear repulsion for one and multiple nuclei, charge and unit handling, separation and translation, no self-interaction.

### 8.2 Discrete operator/solver regression tests

- Analytical/local high-order quadrature matrix element reference, metric Hermiticity and finite potential operator values at a nucleus on a Lobatto node; verify direct callable vs represented field semantics; validate additivity of source operators. Both exact and lumped path.
- Gaussian starting block metric orthogonality, independent radial/angular functions, rank-deficiency diagnostics, deterministic results; a simple multi-shell or p-block initialization test not requiring full expensive SCF.
- One-electron H/He+ using Gygi: compare eigenvalue and orbital to analytical smooth solution with a tractable, explicitly chosen numerical tolerance. Other potentials must demonstrate plausible bound states and regularization trends; do not set their finite-width energies equal to hydrogenic values.
- At least a practical closed-shell He RHF solve and H2 molecular smoke/regression solve with explicit tolerances and total-energy convention. Include RHF/nuclear-repulsion accounting and check electron count. Cover signed extra source in a local potential/electronic test if inexpensive.
- Retain generic external potential M2/M3 operation, exact/lumped mass switching, both RHF strategies and initialization modes, solver failure behavior, verbosity and supported FP32/FP64 behavior.
- Check integration callback/data generation and benchmark schema with small fixtures; no dependence on live external codes or internet in ordinary tests.

Separate mathematical identity tests (must pass within well justified numerical tolerances) from exploratory scientific accuracy benchmarks. Do not tune a regression tolerance after observing an incorrect calculation or remove a failing test solely to make CI green.

## 9. Documentation and final report

Update public docstrings and user documentation. Provide at least:

1. Minimal runnable examples in current real API using AtomsBase-compatible atom and H2 molecule, explicitly supplied grid, electron count/charge and Gaussian guess; one-electron and RHF usage. Include output from actual successful tests/runs and clear units.
2. Family descriptions and equations, parameter-convention examples, smoothing vs accuracy caveat, modern Harrison migration information and signed Gaussian-source example for custom local fields.
3. Explanation of how to choose initial guesses for shells; preserve noninteracting option; limitations for symmetry, charged systems, odd occupations and future reduced-electron calculations.
4. Accuracy/benchmark calling instructions, Psi4 reproduction environment and settings, literature reference provenance, datasets/schema, quick versus extended workloads and example results analysis.
5. A dedicated milestone results Markdown file (suggested `docs/src/milestone4-results.md`). Link it from the relevant documentation index.

The results report must make it possible to review the branch scientifically before merging. Include:

- base/end commit, changed/removed code, test summary and existing/new issues;
- which real electronic structures converged, which did not, and with what criteria;
- potential mathematical validation (normalization, origin, tails, moment identities, Z scaling) and any type limitations;
- side-by-side reference energy/orbital/density comparisons, clear same-model vs point-limit distinction and basis/reference uncertainty. Include selected Psi4 and HelFEM comparisons (where data available), historical comparability and cases that could not be matched;
- grid convergence curves/tables (h, p, box, smoothing, local quadrature, placement, cost). Show separate fixed-model and Coulomb-limit error plots or tables; avoid concluding from one fortuitous energy. Note energy vs density/gradient trends and magnetic-current relevance;
- selected exact/lumped, direct/nested and initialization comparisons, performance/memory/iteration observations; do not imply universal conclusions from one small case;
- practical data-based recommendations for potential family/parameters and future grid-generation design. Which resolutions, smoothing widths and paddings were sufficient under measured conditions? Which observables/system types are uncertain or untested? Highlight the principal limiting error source for each studied case;
- machine-readable dataset location, commands to recreate results and any resource/precondition blockers. All numerical values must derive from actual runs or cited references.

Keep benchmark artifacts compact and source-controlled where appropriate. Avoid committing huge arrays/caches/environments; document how to recreate them.

## 10. Completion / acceptance criteria

This milestone is about **working functionality and reliable characterization, not mandating a particular final accuracy** for atoms like Ne or molecules like water. The following are the merge-review criteria.

- [ ] Existing M1, M2 and M3 tests/regressions pass, or pre-existing unrelated failures explicitly identified and justified. Run tests on supported Julia versions/platform as available; report exact commands/results.
- [ ] AtomsBase-compatible isolated atom/molecule input works with correct geometry, units, occupation, charge, validation and explicit grid. No periodic functionality introduced.
- [ ] Harrison, Gygi and Gaussian electron-attraction potentials are implemented, correct under independent mathematical tests, composed with existing local-operator application; generic signed Gaussian sources usable independently.
- [ ] Obsolete untested/unneeded legacy Harrison code removed; tested/supported paths migrated or justified; documentation describes corrected formula/sign and explicit historical widths.
- [ ] Stable exact-center evaluation and reliable normalization for Gygi; meaningful FP32/FP64 tests and documented precision restrictions.
- [ ] Working deterministic Gaussian starting-orbital helper(s) for required shells and simple molecules. User-provided/noninteracting guesses continue working. No claim to solve the general initial-state problem.
- [ ] At least practical successful one-electron H/He+ and closed-shell atom/molecule (He and H2) calculations, all three nuclear family implementations exercised in real electronic calculations (at least a representative one-electron and/or small RHF case). Other planned systems attempted and transparently recorded; prioritize Be/Ne multi-shell data. E_nn, electronic and total energies reported consistently.
- [ ] Psi4 reference workflow exists, actual comparisons obtained where execution permitted; selected literature references verified and compared when matching tabulated data are available. No requirement for HelFEM reference for every test system. Any external-tool blockers or unavailable data transparently reported.
- [ ] Meaningful reproducible grid/smoothing convergence data including independent h/p, extent, quadrature and placement checks on representative cases. At least small controlled series per family and adequate data beyond H alone. Numeric accuracy, convergence, failures and cost documented explicitly; table of observed accuracy thresholds with uncertainty. No requirement to attain all target levels for all systems, and no fabricated results.
- [ ] Primary benchmarks use exact metric and preferred direct RHF strategy; selected matched comparisons with alternate mass/solver and noninteracting initialization where practical.
- [ ] Data and configurable accuracy drivers support future default-grid research. Do not add a default grid generator in this milestone.
- [ ] Runnable examples and reference/reproduction instructions, concise results report and clean branch prepared for review. Do not merge automatically.

## 11. Suggested implementation order

1. Inspect merged checkout, record baseline tests, audit legacy potential paths and AtomsBase integration.
2. Implement unit-aware isolated system adapter, count validation, point repulsion and shared potential/source interface.
3. Implement and independently test Harrison, Gaussian and Gygi radial kernels (including Gygi coefficient solver and sign), migrate/remove legacy Harrison code. Implement callable integration and exact/lumped operator tests.
4. Implement Gaussian seeds, end-to-end one-electron atom tests, RHF He and H2; then Li+, Be, Ne and molecular cases. Record actual solver failures before considering targeted fixes. Do not change solver physics to force reference agreement.
5. Prepare/run Psi4 reference generation independently of HKQM; select and verify HelFEM/published comparison quantities.
6. Run staged grid/regularization studies, saving configuration and data incrementally. Adjust experiment breadth to actual resource limits while retaining informative refinement series. Produce the analysis and recommendations.
7. Run complete regression/test suite, update docs/results, check diff for unnecessary refactors or large artifacts, and finish with test outcomes and unresolved scientific issues ready for maintainer review.

## 12. Primary literature and project references

[1] R. J. Harrison, G. I. Fann, T. Yanai, Z. Gan and G. Beylkin, *Multiresolution quantum chemistry: Basic theory and initial applications*, J. Chem. Phys. **121**, 11587–11598 (2004). DOI: https://doi.org/10.1063/1.1791051. Original smooth nuclear model and Green's-function/multiwavelet context.

[2] T. Yanai et al., *Multiresolution quantum chemistry in multiwavelet bases: Analytic derivatives for Hartree-Fock and density functional theory*, J. Chem. Phys. **121**, 2866–2876 (2004). DOI: https://doi.org/10.1063/1.1768161. Section III, especially Eqs. 15–20 (Harrison and Gaussian potentials), and discussion of empirical smoothing and resolution. Derivatives are useful context but nuclear forces are not a task in this milestone.

[3] F. Gygi, *All-Electron Plane-Wave Electronic Structure Calculations*, J. Chem. Theory Comput. **19**, 1300–1309 (2023). DOI: https://doi.org/10.1021/acs.jctc.2c01191; open text: https://pmc.ncbi.nlm.nih.gov/articles/PMC9979607/. Eqs. 2–11 and Z scaling specify the ANC construction. Use the consistent exp(h) convention in Section 3.2.

[4] S. Lehtola, *Accuracy of a Recent Regularized Nuclear Potential*, J. Chem. Theory Comput. **19**, 4033–4039 (2023). DOI: https://doi.org/10.1021/acs.jctc.3c00530; preprint: https://arxiv.org/abs/2302.09557. Check supporting information for numerical coefficients and selected atomic HF quantities. HelFEM accuracy and convergence data motivate the comparison; match model, parameter convention and precision.

[5] E. Solala et al., *Optimization of numerical orbitals using the Helmholtz kernel*, J. Chem. Phys. **146**, 084102 (2017). DOI: https://doi.org/10.1063/1.4976557. Historical numerical HF context, including H2, H2O, CO. Verify actual geometry, model and numerical parameters before comparing.

Project code: https://github.com/tjjarvinen/HKQM.jl. Use the current project's own theory and Milestone 1–3 documentation as authoritative for the implemented Galerkin representation and Green's integration conventions. Consult version-matched AtomsBase and Psi4 documentation for their APIs and calculation options.

---

**Desired result:** HKQM can now solve actual isolated atomic and small molecular problems, with three interchangeable smooth nuclear models and practical Gaussian starting orbitals, and has credible numerical and cross-code evidence showing how to choose a grid for the required accuracy. The collected data — rather than assumptions about sufficient grid resolution — will inform the next development steps toward magnetic-current calculations.
