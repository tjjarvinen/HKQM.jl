# HKQM.jl — Milestone 9 follow-up: documentation and examples

**Implementation instructions for Codex**  
**Target:** HKQM.jl after Milestone 9 (PR #140), including the author's subsequent README changes. The documentation review was based on master commit `bd11b95`; inspect the actual working checkout before starting.  
**Objective:** Make HKQM easy to understand and use as a scientific Julia package, while improving the readability of its mathematical methodology. This is an editorial and usability milestone, not a new electronic-structure development milestone.

## 1. Scope and governing principles

The project owner has agreed on the following requirements. They supersede the corresponding presentation choices in the original Milestone 9 instructions.

- Keep public documentation **minimal, informative, readable and useful**.
- Target computational and theoretical chemists and Julia programmers who wish to use HKQM in scientific work. Assume familiarity with basic electronic-structure theory, but not with the numerical methodology or HKQM's interfaces.
- Organize the user guide around **package capabilities**, not around specific example scripts. Teach the public interface directly with small code snippets. Readers must not have to include or inspect files in `examples/` to learn how to use the package.
- Examples complement the documentation by showing complete scientific calculations. They should be plain, readable Julia files, not mini-applications or elaborately abstracted drivers.
- Treat HKQM as an installable Julia package. Use Pkg installation from its Git URL, not a mandatory repository clone.
- Refer users to the published documentation at <https://tjjarvinen.github.io/HKQM.jl/dev/>, not to raw documentation Markdown files on GitHub.
- Improve the mathematical narrative substantially. The original theory page had a better flow; use it as a stylistic reference while preserving the correctness and substance of the current Galerkin methodology.
- Do not restore the magnetic current image to the README. It is an exploratory calculation visualization, not a suitable package illustration or publication-grade scientific figure.
- No separate contributor/developer onboarding guide, exhaustive API catalogue, or detailed internal architecture guide is requested. Useful public programming conventions belong in the ordinary user guide.
- Preserve existing scientific capabilities, historical reports, benchmark data, reproduction scripts and regression tests. Do not mix the legacy and current numerical interfaces.

Prioritize clarity over the number of pages, number of examples, or completeness of keyword coverage. Minimal documentation means avoiding unnecessary content, not compressing important explanations into unreadable text.

### Out of scope

New physical methods, solver algorithms, performance optimization, major visualization improvements, new publication-quality figures, a complete high-resolution ring-current convergence study, removal of legacy code, version bumps, and new contributor documentation are not part of this follow-up. If a documented workflow exposes a small genuine bug, investigate and fix narrowly with a regression test where appropriate; otherwise report the blocker and avoid expanding the scope.

## 2. Establish the baseline

Inspect the working tree and do not overwrite unrelated user edits. Review:

- `README.md`, `Project.toml`, `docs/make.jl`, the current public pages in `docs/src/` and the documentation/CI workflows.
- `examples/README.md`, `examples/poisson-helmholtz.jl`, `examples/electronic-structure.jl`, `examples/magnetic-ring.jl`, `examples/magnetic-models.jl`, and `examples/gpu-electronic-structure.jl`.
- `development/manual/legacy-theory.md` (the archived original theory page) and relevant archived usage pages.
- `development/reports/milestone8-api.md`, `development/reports/milestone9-results.md`, the original Milestone 9 instructions and M9 benchmark inputs/outputs.
- Modern exports, docstrings, implementation and tests in `HKQM.HelmholtzKernel` and `HKQM.QuantumSystem`, and top-level visualization/export functions and the Makie extension.

The archived M8 API guide contains useful information that was lost from the public narrative, especially grid conversion, state/field conventions, initialization and results. Recover only the useful modern information rather than republishing the migration page wholesale.

Use the actual checked-out public API and test results as the authority for code, defaults and mathematical conventions. The examples below describe the desired instructional structure, not permission to invent API signatures.

## 3. README

Write a short conventional Julia package README.

### Required contents

1. Package name, Documentation badge and CI pass/status badge. Keep their existing valid targets or correct them if needed. The documentation badge must link to the published documentation website.
2. A concise description of HKQM's purpose and distinctive capabilities:
   - Real-space numerical electronic structure with Green's functions and finite-element bases.
   - General Poisson and modified Helmholtz operations, states, fields and operator algebra.
   - Custom Hamiltonians and isolated molecular/atomic systems; one-electron solutions, restricted HF, restricted DFT and magnetic response.
   - CPU and GPU execution, within actual supported capabilities.
   - A short attribution to the original DAGE work and its publication.
3. Installation using Julia Pkg:
   ```julia
   using Pkg
   Pkg.add(url="https://github.com/tjjarvinen/HKQM.jl.git")
   ```
4. Two short, complete, runnable quick-start code snippets:
   - **Schrödinger equation:** construct a modest grid, define a smooth attractive external potential, construct a Hamiltonian, solve for a bound state and inspect the resulting energy/convergence. Use settings that actually work on a small CPU calculation.
   - **H₂:** construct a molecule, choose a supported regularized nuclear potential, run a restricted molecular electronic structure calculation and inspect the result. Prefer AtomsSystems.jl for a friendly geometry-construction interface through AtomsBase. Check its current installation and construction APIs and explicitly identify its installation and imports. It must not become a mandatory HKQM dependency just for an example. Prefer automatic grid generation if a small, reliable configuration can be validated; otherwise show a simple explicit grid. RHF alone is sufficient for the quick start; a B3LYP restart is optional if it remains short and useful.

Both snippets must use the modern interfaces, contain all required imports and variables, and be validated in a normal Julia environment. Avoid depending on the other snippet or on a repository example. Use the actual model and convergence settings that pass; do not imply that smoothing/model error has been eliminated.

Do not reintroduce the removed ring figure, raw `.md` documentation links, long benchmark tables, milestone history or development plans. Keep detailed parameter explanations in the published manual.

## 4. Installation and documentation navigation

### Installation and links

Use the Git URL with Pkg.add for ordinary users. This works even when a package is not registered. Show how to add explicitly needed packages to the same user environment (Unitful/UnitfulAtomic, AtomsSystems or AtomsBase, optional Makie or GPU backend as appropriate). Julia environments should be ordinary user project environments, not the HKQM source checkout.

Use modern imports, for example:

```julia
using HKQM.HelmholtzKernel
using HKQM.QuantumSystem
using Unitful, UnitfulAtomic
```

Avoid importing conflicting legacy exports at the HKQM top level. Explain the namespace distinction once, briefly. Explicitly import top-level plotting/export functions where used.

Prefer published documentation links for references from README and other repository files. Within the built manual use Documenter cross-references (e.g. `@ref`) or appropriate generated local page links. Repository links are appropriate for downloadable examples, source, benchmarks and historical reports, but not as a substitute for the rendered manual. Check the actual Documenter URLs and anchor targets; do not guess them.

For the purposes of validating changes before they are on GitHub, a temporary local environment with the edited checkout developed as a dependency is appropriate; that is an internal validation technique, not the public installation workflow. Also check that all additional dependencies explicitly imported by users/examples are declared in that user environment, rather than relying on transitive dependencies.

### Minimal navigation

Organize the manual approximately as follows; group related content rather than creating many tiny pages.

| Section | Purpose |
| --- | --- |
| Introduction | What HKQM is, capabilities, limitations, installation and pointers into the manual |
| Getting started | Core grids, states, fields, operators and Green's-function operations |
| Electronic structure | Hamiltonians, molecular inputs, potentials, initialization, solvers, results |
| Magnetic calculations | Finite fields, response, currents, integration, visualization |
| Numerical settings | Grid accuracy, convergence, precision, memory, CPU/GPU settings |
| Theory | Progressively written mathematical methodology; retain suitable thematic subpages |
| Examples | Short descriptions and links to the standalone example scripts |

Keep the current successful visualization page as a compact subsection or linked page if that avoids duplication. The exact filenames and number of pages are flexible. Do not recreate a milestone-by-milestone public manual. Preserve historical documentation and reports in development material.

No separate contributor instructions, development setup page, architecture textbook or exhaustive API reference are needed. Retain and improve essential public docstrings where helpful, and use concise references to relevant functions instead of long keyword tables.

## 5. Rewrite the practical user guide

Teach the concepts and interfaces directly with simple snippets that define their inputs, or explicitly continue earlier snippets **within the manual**. Do not rely on `include("examples/...")`, `hydrogen_molecule()`, `magnetic_ring()` or other example helpers to explain fundamental operations.

The guide should be scientifically useful without becoming an electronic structure textbook. Use a short explanation of the operation, a representative code fragment and a few practical notes. Avoid repeating the same code or explanation on multiple pages.

### 5.1 Grids, states, fields and operators

Cover:
- Symmetric boxes, nonuniform axes, generated molecular grids, element width, local degree versus node count, shared Lobatto endpoints and actual global array size. Explain full side length vs half-width.
- Continuous Lobatto basis for current electronic solvers; Legendre basis for supported Green operations. Distinguish exact and lumped metrics without overwhelming the introductory section.
- State and scalar/vector field construction, access to grid and coefficients, physical units, normalization, integration, gradients/divergence and useful arithmetic.
- Native-coordinate callback conventions: coordinate numbers depend on grid units; bare numerical energy values/default units versus explicit Unitful energies. Explain normalized coefficients in the numerical native volume and physical density units, not an incorrect blanket statement that callbacks always use bohr.
- Operator application/composition and metric expectation values. Show the difference between pointwise sampled-field multiplication and Galerkin-projected multiplication via a local operator.
- Poisson and modified Helmholtz actions, positive kernel convolution vs PDE solve normalized by 4π, wavenumber units, and a concise example not requiring an electronic system. Mention load/projection distinction where useful.
- Grid compatibility and storage/precision transfer: same physical geometry, layout and metric are required for existing coefficient-copy paths. Do not promise arbitrary regridding or interpolation. Explain mutating operations/ownership where relevant to avoiding incorrect calculations.

Include a few direct examples of building a potential, constructing a Hamiltonian and applying an operator. Explain the most commonly needed functions without cataloguing every exported type.

### 5.2 Electronic structure

Cover both workflows: arbitrary local Hamiltonians and isolated molecular systems via AtomsBase. For molecular inputs use an approachable geometry example; AtomsSystems can be used if verified, but retain the explanation that the package accepts AtomsBase systems, not only one geometry library.

- Explain the role and selection of `GaussianNucleus`, `Harrison` (width and empirical accuracy parameter), and `Gygi` (sharpness) nuclear models. Discuss the practical trade-off between smoothing and spatial resolution, not unsupported universal recommendations. The smoothing-scale limit and fixed-model discretization convergence are different. Do not misrepresent these regularizations as ordinary effective-core potentials.
- Show explicit or automatic grid selection and the scope/limits of supported occupations and molecular charge. If seeds are generated for only certain atomic shells or molecules, state this clearly.
- Show initial orbitals constructed from Cartesian Gaussians and combinations, user-supplied states, initialization strategies and restarting from compatible prior results (including HF-to-DFT).
- Present `eigensolve`, `rhf`, and `dft` directly. Clarify that the integer argument counts states in the eigensolver and electrons in restricted SCF. Explain required input/functional selection, closed-shell restrictions, and how to inspect a result.
- Explain physical orbital vs electronic vs total molecular energy (including nuclear repulsion only when appropriate), number and charge densities, occupations, overlaps, expectation values, energy components and frozen Fock/KS operators. Use a few practical snippets, not a complete list of all result methods.
- Explain numerical shift vs physical orbital energy, damping and convergence tolerances; direct readers to the numerical settings page for troubleshooting. A converged solver is not evidence that the basis or physical model is accurate.

Where useful, recover concise guidance and verified usage from the archived M4/M5/M8 documentation. Do not restore obsolete or legacy interfaces.

### 5.3 Magnetic calculations and visualization

Do not make the user run the Gaussian ring driver in order to learn the magnetic API.

- Introduce construction of a uniform magnetic field/vector potential and a finite-field Hamiltonian, including the origin and sign conventions.
- Present the general workflow from a converged electronic structure result to `uniform_magnetic_response`, with valid inputs for both isolated molecular and custom-Hamiltonian cases. Explain when the custom vector-potential `magnetic_response` form is useful. Show a short self-contained or clearly continued in-manual snippet.
- Distinguish finite-field charge current from the directional magnetic derivative and their physical units.
- Explain total, paramagnetic/diamagnetic and individual/orbital-group current contributions; distinguish gauge-dependent terms from locally diatropic/paratropic circulation.
- Explain primal and tangent residuals, response iteration convergence, magnetic moment and magnetizability, current continuity, and field/gauge/finite-basis checks.
- Describe current flux through element faces with physical ranges, normal direction, sign convention and conversion to nA/T. Make clear how signed normal flux differs from local azimuthal circulation. For the standard ring use the established +z field and +y normal; for arbitrary field directions do not imply that this fixed cut is always the intended circulation measurement.
- Present ordinary Makie plotting and ParaView export of already calculated fields, with optional dependency installation and field/coordinate metadata; distinguish visual interpolation from quantitative numerical integration.

Use the ring example as an optional scientific illustration or separate example link, not as the prerequisite or defining workflow. The existing exploratory figure may remain in an example-specific context with accurate caption and limitations if useful; do not use it as a README/package promotional figure. Modern toroidal–poloidal decomposition is not implemented; do not present legacy functionality as a modern capability.

### 5.4 Numerical settings and troubleshooting

Provide practical, short guidance:
- Choose a starting grid; explain automatic-grid heuristics and padding/resolution presets, and the need to test orbital localization and relevant observables.
- Distinguish box-size convergence, element-width and polynomial-degree convergence, smoothing-scale convergence, local/XC quadrature, auxiliary quadrature and cutoff/tail error, solver residual and magnetic response iteration error. Provide concrete directions for investigating one source at a time.
- Use existing Gaussian accuracy diagnostics for the Green operators. Do not claim that they certify molecular accuracy.
- Discuss what to inspect when a calculation fails: unbound candidates, large residuals, initial-state symmetry/subspace, unstable steps, nonconvergent tangent residual, and poor continuity. Show a few useful controls and what they mean, including shift, damping, maxiter and verbosity. Avoid presenting a single universal optimal parameter set.
- Distinguish coordinate precision, kernel storage precision, state/field coefficient precision and BigFloat construction precision. Clearly state supported complete SCF/eigensolver/response number types versus more general kernel operations and the Libxc precision/derivative limits.
- Cover CPU/GPU array types, thread settings where practically useful, explicit staged Libxc vs device-native Libxc policy and native-library requirements. Do not imply untested hardware support was newly verified.
- Explain memory estimates, local-workspace limits, XC batching and native unit constants (MiB/GiB, etc.), including the difference between an estimator budget and a hard runtime or total process memory limit. Do not promise that the full differentiated electronic calculation fits on a device merely because its grid can be built.

## 6. Rewrite theory for readability

The current five theory topics are a sensible logical organization, but their text must be substantially rewritten. Use `development/manual/legacy-theory.md` as a reference for narrative flow, never as the authority for current formulas. Use the modern source/tests and the Milestone 9 derivations to check mathematical content.

**The goal is not to shorten the theory at all costs.** It is acceptable for a derivation to take more lines if that makes it easier to follow. Preserve important mathematical content; remove repetition and implementation distractions.

### Writing requirements

- Start each section with its mathematical or physical objective and explain the relationship to the previous section.
- Explain the motivation for transformations before or after displaying them. Introduce symbols gradually and define their meanings and units/conventions.
- Use displayed equations for substantive formulas, multi-term expressions, definitions and derivation steps. Reserve inline mathematics for short symbols or simple expressions. Avoid long paragraphs densely interleaved with inline formulas.
- Use natural prose between equations. Do not introduce multiple new definitions in one compressed paragraph.
- Include intermediate steps when they clarify the logic; avoid both unexplained jumps and an undifferentiated wall of equations.
- Keep the main mathematical narrative independent of function names, file names, storage and backend implementation. Place implementation correspondences and numerical evaluation details in short separate subsections after deriving the method; use cross-links to practical numerical settings.
- Prefer explanatory diagrams or small flow charts when a relationship is difficult to follow (not decorative figures). In particular, show how the final Gaussian kernel integral is reduced to simpler integrals. Avoid a diagram that replaces the actual derivation.
- Keep earlier scientific attribution and verified references; distinguish the prior DAGE methodology from the new Galerkin representation and numerical developments.

### Content and correctness requirements

Retain the logical progression:

1. **Green's functions:** introduce the physical differential equations, inversion by a Green's function, free-space boundary treatment, Poisson vs modified Helmholtz equations, kernel normalization/sign, and Gaussian separation. Explain why the free-space inverse works over a finite source representation and the separate errors this introduces. Distinguish physical bound-state energies from the fixed negative numerical shift used in the solver.
2. **Galerkin discretization:** explain element polynomials, continuous global coefficients, shared endpoints, tensor-product basis, mass and stiffness matrices, weak loads and mass projection. Explain quadrature vs interpolation nodes and the exact/lumped distinction. Establish the mathematical operator before discussing tensor execution or storage. Show the complete path from source coefficients to the projected Green result.
3. **Gaussian factor construction and integration:** start from the desired element-pair/global Gaussian factor; derive the affine pair-coordinate transformation and its Jacobian, coefficient matrices and polynomial moment integral; progressively reduce the moment to one-dimensional terms and the elementary Gaussian/error-function primitives. Keep the final integral and the purpose of each intermediate quantity visible throughout. Check limits, indices, signs, prefactors, powers, and t=0 behavior. Then discuss analytic recurrence versus numerical cancellation, guard precision and storage rounding, auxiliary integration and leading tail correction, along with their validity limitations. Explain the shared auxiliary variable and separation into three spatial factors rather than suggesting independent auxiliary integrals. Put algorithm and source-function mapping after the derivation.
4. **Electronic structure:** start from known Schrödinger, restricted HF and KSDFT equations. Derive/use the residual preconditioning and direct integral forms with correct signs, kinetic factors and occupation accounting. Explain orthonormalization in the active metric, accessible subspace and convergence. Treat Hartree and exchange products, projected operator actions and weak XC variation. Clarify that Libxc supplies the energy per electron (zk); HKQM forms the energy per volume as rho*zk and uses the appropriate derivatives. Preserve global hybrid exchange accounting, supported functional classes and nuclear potential theory, including model limitations.
5. **Magnetic response:** introduce the general minimal-coupling Hamiltonian with signed electron charge, noncommuting linear terms, uniform vector potential and gauge transformation. Explain weak magnetic kinetic action and the field-free resolvent, finite-field solutions, fixed-iteration ForwardDiff through SCF and its limitations, and occupation-weighted current expression and projection. Distinguish finite-field/response units, gauge-dependent paramagnetic/diamagnetic contributions, local circulation, face flux and moment/magnetizability. Keep numerical convergence and continuity separate from theoretical identities.

The introductory and concluding descriptions should make the entire method understandable even to a reader who skips selected technical derivation details. Do not silently simplify away the novel mathematical work or present unsupported approximations as exact.

## 7. Simplify the public examples

Replace the existing public examples' presentation with plain Julia scripts. They are complete applications of concepts already explained in the manual, not the source of the manual itself.

### Required style

- Regular Julia source files with ordinary comments between calculation steps. Remove notebook cell markers and long markdown-in-comments narratives.
- Visible, directly editable parameters, near the beginning or at the operation where they matter.
- Readable names and direct public API calls. Keep functions for genuine reusable mathematical operations or where they improve clarity; do not wrap the entire workflow in an elaborate function with dozens of keywords.
- No custom CLI parsing, environment-variable configuration, performance logging infrastructure, elaborate reporting/return structures or unnecessary abstractions in public educational examples.
- Avoid test fixture dependencies, repository-relative paths and hidden imports. Prefer scripts that run after download in a user-created environment with documented dependencies. A simple optional plot/export block or commented alternative is fine.
- Comments explain scientific choices and useful options; do not mechanically restate code.
- Check convergence before presenting properties. Fail clearly or label invalid/unconverged diagnostic output. Do not quietly export an unconverged result as scientific data.

### Example suite

1. **Poisson/Helmholtz:** use a Gaussian and analytic/manufactured reference solutions or the existing accuracy diagnostics. Show both operators and actual error measures, with a comment on refinement. Keep it a small CPU example.
2. **Molecular electronic structure:** complete H₂ calculation, including geometry, nuclear model, grid and seed where needed, RHF, B3LYP restart, energy/density analysis. Use AtomsSystems in the README H₂ quick start if verified; it is also reasonable in the full example. The example must transparently show the public molecular API. Avoid duplicating a solver framework or turning H₂ into a large test suite.
3. **Six-center Gaussian magnetic ring:** retain the established scientific model and B3LYP primary functional, with RHF and BLYP options where useful. See Section 7.1.
4. **GPU workflow:** show how to run a simple existing physical calculation on an optional backend, using a clear array type/backend and XC mode. Use staged XC explicitly if a native GPU Libxc is not configured; no misleading CPU fallback or unnecessary installation burden. Prefer a small readable script, not a command-line wrapper for the CPU lesson. Explain the native-library option in the numerical settings guide, not long low-level interop code in the example.

Provide a short examples index (README or published examples page as appropriate) listing purpose, dependencies, how to download/run, and expected output/resource class. Do not repeat the manual there or make the reader clone the repository. Public instructions should work with Pkg-added HKQM and required optional dependencies.

### 7.1 Gaussian ring flagship

Retain the scientific model: six attractive Gaussian wells on a 2.2 bohr ring in the xy plane, depth 5 hartree, exponents (0.65, 0.65, 0.85) bohr⁻², six electrons occupying three spatial orbitals; symmetric and first cosine/sine angular Gaussian seeds (exponent 0.75 bohr⁻²), field along +z with origin at the ring center. Preserve the existing model exactly unless a justified correction is required. This is an external-potential model, not an all-electron benzene calculation.

The public script should visibly proceed through:
1. Imports and the calculation settings.
2. Grid construction.
3. Gaussian centers and potential.
4. Initial orbital combinations.
5. Converged electronic HF or DFT reference.
6. Magnetic response and its residual diagnostics.
7. Current extraction, physically meaningful flux cut, unit conversion and optional contributions/properties.
8. Optional visualization or VTK export.

Use the already measured 33³ exact-mass B3LYP case as the practical public configuration: 12 bohr full box, four elements per axis, nine local nodes, Float64, the established auxiliary rule/tail, SCF shift -4.5, damping 0.45, residual tolerance 2e-7 hartree, response 105 sweeps, shift -3, damping 0.55. Check the rest of the recorded configuration in the M9 report and original driver; validate the simplified example. The prior 33³ B3LYP net flux is about -12.92 nA/T, RHF about -13.00 nA/T, with the established +y normal and physical half-plane x=0..6 bohr, z=-6..6 bohr at y=0. These are previously measured pilot results, not converged benzene values. Report actual resource class and the limits of these results.

Larger 129³ and 257³ research configurations remain targets. No complete reference-plus-response at those resolutions has been recorded in M9. Do not automatically start these expensive runs in public examples or claim their completion. A comment can point to refinement settings and the historical study. Keep the 15³ setup check if useful to validation, but do not describe it as a converged magnetic example.

### 7.2 Preserve reproducibility and testing

The current M9 `magnetic-ring.jl` driver has valuable CLI, resource planning, analysis and logging features for benchmark and reproducibility workflows. Keep its behavior in a suitable development/benchmark location if replacing the public file with a simpler script. Likewise retain necessary existing helper functions used by tests and historical reports. Do not discard existing evidence or make a public example carry old development machinery solely because benchmark scripts use it.

Inventory include paths, benchmark launchers, archive links, plotting/VTK fixtures and test references before moving files. Update all affected references, including M7/M8 regression and M9 finite-field/reproduction scripts. Preserve the recorded scientific inputs and outputs, and do not rewrite historical results as if they were newly obtained. Keep the original instructions and reports intact except for necessary path corrections, with the new follow-up recorded separately.

## 8. Validation and acceptance

### Functional checks

- Validate the two README quick-start snippets in an isolated Julia user environment with the actual explicit dependencies, importing the edited package. Verify the AtomsSystems geometry construction API and compatibility before using it. If AtomsSystems cannot be used with the current package versions, explain the verified limitation and use a straightforward AtomsBase-compatible fallback rather than inventing syntax.
- Execute the practical documentation snippets (individually or as explicitly grouped sequences), especially modern namespace imports, grid and field operations, molecular calculations, restarts, units, response/flux and visualization setup.
- Execute the small CPU examples from a user environment outside the repository example directory, not relying on the source checkout as the active project. Validate the actual independent execution prerequisites.
- Run the practical 33³ magnetic example if resources permit; compare residuals, occupations, continuity and flux with the recorded M9 configuration. If it cannot be rerun, record that clearly and do not claim new validation. Do not launch the large target-grid calculations in this milestone.
- Test optional plotting/export where available, GPU example imports/instructions and execution only with actual hardware/library availability. Report untested modes explicitly; no invented timings.
- Run regression tests, particularly the tests and reproduction paths affected by moving examples and fixtures. Retain the package's existing CI standards. Where useful, add small executable snippet checks or Documenter doctests without turning documentation builds into costly scientific workloads. Do not run full magnetic response computations on every docs build.

### Editorial and scientific checks

- Build the Documenter site; verify links, navigation, badges, rendered math, code blocks, image paths and anchor/cross-reference resolution. Inspect rendered theory pages for readability, not just syntax.
- Compare the final theory with the M9 equations and implementation; verify signs, factors, units, limitations and notation. Check the long derivations for progressive flow and remove math-heavy inline sentences. Keep numerical implementation notes separate from main derivations.
- Read the guide once as a computational chemist: can one define a new problem, choose settings, solve it, inspect convergence and obtain properties without opening an example?
- Read the guide once as a Julia user: can one construct and combine states, fields and operators, use the public solvers, and understand unit/representation conventions without inspecting internal source?
- Read each example in sequence: is the scientific workflow apparent, can settings be changed directly, are the imports and variables explicit, and is there unnecessary framework code?
- Verify that README uses the hosted documentation badge, has no ring figure, uses Pkg installation and contains the two small examples. Check that the ordinary manual does not instruct users to clone the repository.

## 9. Deliverables and handoff

Make the changes in the HKQM repository and provide a concise follow-up results note in the existing development/report structure (e.g. `development/reports/milestone9-follow-up-results.md`).

Record:
- Files/pages changed and where complex experimental/reproduction drivers were retained.
- Any public interface inaccuracies corrected and any narrowly scoped code fixes, with tests.
- Which README snippets, guide snippets, standalone examples, tests and documentation builds were run and their outcomes.
- Actual validated settings/resource measurements if rerun; historical results must be identified as such.
- Any remaining limitations or unavailable validation (GPU, optional libraries, expensive calculations).
- Any deviations from these requirements and the reason.

Do not automatically publish, tag a release or change the package version as part of this task.

**Final success criterion:** A computational chemist can use HKQM for a new calculation after reading the minimal user guide, and a Julia programmer can understand and use the public abstractions without reverse-engineering the source. Examples are concise independent scientific applications. The theory is mathematically rigorous but reads as a coherent explanation of the numerical method. The README is a conventional, approachable Julia package entry point.
