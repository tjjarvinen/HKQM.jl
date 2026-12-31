# HKQM.jl — Milestone 8: Public API review and visualization

**Implementation instructions for Codex**  
**Target:** HKQM.jl, master following Milestone 7 magnetic-current work (PR #137, commit `01c787d` as the reviewed baseline; check the actual current checkout before changing anything).  
**Purpose:** prepare the rewritten Galerkin/Green's-function implementation for v0.3 by making the public interfaces coherent, convenient, and suitable for scientific research. This is a separate milestone before the final documentation and release work.

## 0. Scope, priorities, and working procedure

The design decisions in Parts 1–8 below were reviewed with the project author. Treat those decisions as the intended public API. The examples describe target interfaces, not proof that the methods already exist. Inspect code, tests, and existing documentation to determine what needs to be added, changed, or merely documented.

The central principles are:

- HKQM is a general finite-element numerical quantum mechanics and Green's-function toolkit, with molecular electronic structure as an important application. Keep the general Poisson/Helmholtz machinery in `HelmholtzKernel` independent of quantum-specific assumptions where possible.
- The operator algebra is a major scientific feature. Preserve its composability, adjoints, and expectation-value capabilities. Convenience wrappers must not obscure or restrict low-level access.
- Prefer Julia dispatch, explicit types, and simple keyword arguments. No mandatory solver or resources configuration structs.
- Exact Galerkin mass is the default; lumped mass is an explicit option. Do not silently substitute one approximation for the other.
- Preserve the mathematics and already validated numerical algorithms unless a specific correctness issue is discovered. Separate interface migration from numerical changes; report any changed numerical results and why.
- Maintain CPU and vendor-neutral GPU support. Array type specifies numerical storage; numerical type specifies precision. Do not silently downcast, move a calculation across devices, or change the electronic model.
- Establish working visualization APIs, not finely tuned plot defaults or article-quality images. Scientific production calculations and quantitative benzene comparisons belong after v0.3.

### Suggested implementation sequence

1. Inspect the repository; record current commit, public methods, exports, tests, and documentation. Run the default CPU suite as a baseline. Inspect the existing GPU, magnetic, plotting, and VTK scripts rather than starting parallel implementations.
2. Part 1: grids, type/storage handling, `Base.show`, exact mass default.
3. Part 2: field/operator semantics and migration of all internal call sites.
4. Part 3: load versus projected Green-operator interfaces. Regression tests for both mass choices.
5. Parts 4–5: atomic/potential interfaces, common solver calling conventions, results, restart, and operator constructors.
6. Part 6: resources, memory constants, backend conversions, XC mode selection.
7. Part 7: properties, magnetic-response integration and diagnostics.
8. Part 8: Makie extension, export, examples; update docs and run final tests.

Use small coherent commits. Run focused tests after each stage. Do not merge a partially migrated implementation in which old and new field or load semantics are mixed. Prefer shared implementations over duplicate convenience paths. Track any remaining limitations in the final report.

### Repository reference points

Inspect `src/submodules/HelmholtzKernel`, `src/submodules/QuantumSystem`, package exports, extension mechanism, and relevant tests. Documentation and examples on the reviewed master include:

- `docs/src/galerkin-kernels.md`, `bound-states.md`, `hartree-fock.md`, `density-functional-theory.md`, `isolated-systems.md`, `gpu-electronic-structure.md`, `magnetic-calculations.md`, `visualization.md`, and milestone reports 1–7.
- `examples/current-makie.jl`, `current-export.jl`, `magnetic-ring.jl`, `magnetic-models.jl`, `validate-current-vtr.py`, and the older `visualize_wave_function.jl`.

Do not assume the old top-level/legacy implementation has identical tensor layouts, units, or sign conventions. Target the modern submodule paths. Do not resurrect the old Fortran or legacy Julia integrator or toroidal/poloidal solver as a shortcut.

---

## 1. Grid interface

### 1.1 Constructors and terminology

Retain existing low-level constructors for explicit element boundaries, nonuniform axes, individual axis bases, and quadrature policies. Add the keyword-based convenience construction (Option B):

```julia
grid = ElementGridSymmetricBox(
    Float32, 12u"bohr";
    nelements = 8,
    npoints = 9,
    array_type = Array,
    mass_matrix = :exact
)
```

With AMDGPU or CUDA loaded, the user can set `array_type=ROCArray` or `CuArray` respectively. The size of the symmetric box is the **full side length**, not the half-width: 12 bohr spans −6 to +6 bohr about the origin. Preserve explicit non-cubic, nonuniform and off-origin grid construction. Allow per-axis counts where supported by the existing implementation; validate incompatible arguments.

Use `npoints` for the number of local basis nodes and `degree = npoints - 1` for polynomial degree. Make the distinction from total unique spatial grid points clear; a Lobatto grid with shared element endpoints does not have `nelements*npoints` distinct nodes. If offering both `npoints` and `degree` as constructor keywords, reject conflicting values. Update public documentation, examples and diagnostic labels that currently use ambiguous “order”.

Set `mass_matrix=:exact` as the default in all modern convenience constructors, including automatic grid generation. Preserve `:lumped` explicitly. Make sure legacy tests or comparisons intended to use lumped mass specify it.

### 1.2 Automatic isolated-system grids

Add `generate_grid` for an AtomsBase-compatible system or a collection of positions. Default geometry is an axis-aligned box containing all positions plus padding on each side, without moving or recentering the supplied geometry. Generate an appropriate number of elements per axis from the target width. Offer explicit override of padding, resolution parameters, local npoints, number type, array type, mass matrix and existing relevant quadrature controls.

```julia
grid = generate_grid(system;
    resolution = :medium,
    padding = :medium,
    array_type = Array
)
```

Three independent resolution presets and three independent padding presets are agreed. Initial, adjustable heuristics (not accuracy guarantees):

| Preset | Target maximum element width | Local npoints |
|---|---:|---:|
| :low | 4 bohr | 9 |
| :medium (default) | 3 bohr | 9 |
| :high | 2 bohr | 9 |

| Padding preset | Extension beyond bounding coordinates per side |
|---|---:|
| :low | 4 bohr |
| :medium (default) | 6 bohr |
| :high | 8 bohr |

Use at least one valid element per axis even for atoms or degenerate geometrical extents. Accept Unitful coordinates and physical length overrides; document the convention for any bare numeric positions/lengths. Validate nonempty input, isolated geometry where appropriate, positive widths and padding. Preserve more flexible low-level construction. Do not claim these heuristics resolve sharp nuclear potentials or deliver a requested energy accuracy; eventual tuning belongs to later benchmarks.

### 1.3 Numerical and array types; conversion

Preserve the current `similar(grid)` and `similar(grid, T)` semantics for allocating raw grid-shaped arrays using the grid's storage backend. Do not repurpose `similar` to mean reconstructing a grid.

Improve/preserve explicit grid conversion:

```julia
gpu_grid = ElementGridArray(cpu_grid; array_type=ROCArray)
cpu_grid2 = ElementGridArray(gpu_grid; array_type=Array)
grid32 = ElementGridArray(Float32, cpu_grid; array_type=Array)
```

For storage-only conversions, reuse the existing factors by transferring them, including all necessary mass and kernel factors. Preserve spatial geometry, units, layout, quadrature and tail policy. For numerical-type changes, rebuild numerical factors where needed (especially when increasing precision); changing a previously rounded array from Float32 to Float64 does not restore lost precision. Preserve reliable high-precision kernel construction logic. CPU metadata and coordinate arrays may remain host resident as in the modern implementation.

Implement meaningful `Base.show` (compact and MIME text/plain) for grids, displaying geometry, local nodes/degree, number of elements/unique nodes per axis, physical length unit, array storage/numerical type, mass metric and relevant integration settings without dumping large arrays. Test default, exact/lumped, nonuniform geometry, conversions, and display.

---

## 2. States, fields, and operator algebra

### 2.1 QuantumState

Retain `QuantumState` and existing state algebra, normalization, metric-aware brackets, and `similar(ψ[, T])` functionality. Add or standardize a convenient function-based state constructor, and public accessors `get_values`, `get_elementgrid`, `size`, `eltype`, `unit` where meaningful. Include compact and useful detailed displays.

```julia
ψ = QuantumState(grid, (x,y,z) -> exp(-(x*x+y*y+z*z)))
ψ_gpu = QuantumState(gpu_grid, ψ)
```

For conversion to an equivalent basis on another backend/type, explicitly copy/convert coefficients and preserve legitimate units. Reject incompatible geometry/layout/metric or require explicit regridding; do not pretend a storage transfer is interpolation. Preserve existing native-coordinate volume and normalized-state coefficient convention (currently normalized state coefficients are numerical and NoUnits); document how physical densities and units derive from it.

### 2.2 Fields versus operators (Option B)

Introduce general `ScalarField` and `VectorField` types for grid-defined spatial numeric data. The old modern `ScalarOperator` nodal-data semantics are essentially `ScalarField`. Move the relevant field algebra and accessors to these types, including supported arithmetic, components/indexing, pointwise products, scalars, grid compatibility, units, storage conversion and `similar` as appropriate. Vector operations should have consistent xyz order, units and conventional dot/cross semantics. Check the existing vector cross implementation for the suspected incorrect y-component sign; fix only with regression tests.

Use the new `ScalarOperator` name for a genuine projected local multiplication operator, using the existing modern `LocalPotential` machinery as its foundation. Accept a callable or a numerical `ScalarField`. Preserve the existing callable evaluation at per-element Gauss–Legendre nodes and numerical-field interpolation for exact projection, as well as the lumped nodal implementation. `LocalPotential` remains a user-friendly **energy-valued** constructor for the same projected operator semantics. A scalar field is data; an operator acts on states.

```julia
a = ScalarField(grid, values_a)
b = ScalarField(grid, values_b)
ab = a * b                       # pointwise field values

A = ScalarOperator(a)
B = ScalarOperator(b)
ψ2 = (A * B) * ψ                 # sequential operator composition
V = LocalPotential(f)            # callable potential (energy-valued)
```

Under the exact metric, projected multiplication generally does not commute with forming a pointwise product before projection: applying M⁻¹ L_a M⁻¹ L_b is not generally equivalent to M⁻¹ L_ab. Document this prominently using runnable examples, including exact versus lumped behavior. Distinguish interpolated fields and direct callable products; preserve independent local quadrature control.

Preserve/generalize operator addition, multiplication/composition, scalar multiplication, adjoint including reverse-order composition, application to states, bra-ket and vector operator algebra. Physical adjoints must be consistent with the active mass metric. Do not replace projected operators with elementwise arrays merely to simplify implementation. Preserve low-level projected load/projector APIs, workspace use and in-place application.

Audit every use of the old `ScalarOperator` (density, Coulomb potential, derivative/magnetic code, local potentials, algebra, exports, tests and docs). Decide whether that use denotes a numerical field or an operator; do not blindly rename. Internal Coulomb/HF/XC/magnetic algorithms must still have their original discretizations and signs. Update existing tests to distinguish the new semantics and add explicit tests for complex fields/operators, adjoints under exact and lumped metrics, pointwise versus projected products and compatible/incompatible units/grids.

---

## 3. General Green's-function interface

Maintain a clear distinction between the assembly of a weak Galerkin load and the projected coefficient vector obtained by solving the mass-matrix system. Review the current low-level `apply_poisson!` and `apply_helmholtz!` implementations: the modern allocating paths already incorporate projection while the old in-place paths assemble loads.

Target public naming:

```julia
poisson_load!(load, grid, f; workspace)
helmholtz_load!(load, grid, f, k; workspace)
project_load!(out, grid, load; ...)     # retain existing actual signature as appropriate

u = apply_poisson(grid, f)
apply_poisson!(out, grid, f; workspace)
v = apply_helmholtz(grid, f, k)
apply_helmholtz!(out, grid, f, k; workspace)
```

Make the allocating and bang forms of the same `apply_*` operation mathematically equivalent: both return/write the projected coefficients. Retain the distinct load-only interfaces for performance and application-specific use. Update **every** existing internal call that intended the unprojected load, including HF, DFT, magnetic and resource benchmarks. Avoid double projection. Preserve workspace/alias requirements and reusable scratch. Retain the array-based API for general numerical use.

Document the exact normalization:

- `apply_poisson` uses convolution with **positive** 1/r; −Δu = 4π f in free-space convention.
- `apply_helmholtz` uses **positive** exp(−kr)/r; (−Δ + k²)u = 4π f. This is the modified Helmholtz equation, not oscillatory Helmholtz. Follow existing k validation and physical units.
- Provide normalized `solve_poisson` and `solve_helmholtz` convenience functions for −Δu=f and (−Δ+k²)u=f, using 1/(4π) times the unnormalized apply result. Implement without changing existing physics call sites. In the numerical calculation the source box remains finite; these are free-space integral operators, not a new bounded-domain boundary condition solver.

Add overloads for `ScalarField` returning `ScalarField`, preserving grid/backend and appropriate source units multiplied by length squared. Keep generic numerical methods independent of quantum types. In `QuantumSystem`, provide or preserve `PoissonOperator()` and `HelmholtzOperator(k)` as unnormalized positive kernel operators that compose with the quantum operator algebra. Maintain numerical type/complex/AD compatibility within existing supported combinations.

Tests: existing analytic Gaussian accuracy and kernel diagnostics, independent load/project vs allocate/bang comparisons, exact and lumped, physical units, dimensions, real/complex and supported forward derivatives, CPU and device kernels where available. Do not silently change the quadrature, tail correction or kernel formulas. Improve `GreenWorkspace` and relevant diagnostic displays, retaining the ability for a user to call accuracy diagnostics.

---

## 4. Atomic systems and potential construction

### 4.1 AtomsBase and convenience layers

Preserve direct AtomsBase interoperability; do not create an HKQM-specific atomic system. Retain low-level grid control, allow omission of the grid in molecular solver wrappers using the automatic grid rules from Part 1, and give the user straightforward ways to select its presets/overrides. Keep isolated/Unitful positions, inside-grid and supported-occupation validation. Do not infer fictitious atoms for generic potentials.

```julia
result = rhf(system; nuclear_potential=Gygi(a=2.0))
result = rhf(system; grid, nuclear_potential=Gygi(a=2.0))
```

**Require explicit nuclear potential model selection for v0.3.** A nuclear regularization changes the Hamiltonian; a defensible default requires later benchmarks. Include an informative error if omitted where a physical nuclear model is needed. General potential calculations must not require a nuclear model.

### 4.2 Models and potential composition

Preserve the modern `Harrison`, `Gygi`, and `GaussianNucleus` models. Preserve `NuclearPotential(system, model)`, including atom- and element-specific overrides and resolved parameters (atom > element > common model), signed `GaussianSource`, and extra callable potentials. Keep the modern validated forms; do not reintroduce the old incorrect Harrison sign/width convention from legacy code. Provide a documented extension interface for user-defined radial nuclear models without changing the core package; keep future pseudopotential/cubes–bubbles work out of scope.

```julia
Vnuc = NuclearPotential(system, Gygi(a=2.0);
    by_element=Dict(8 => Gygi(a=3.0)),
    by_atom=Dict(2 => GaussianNucleus(c=0.2)))
V = LocalPotential(local_fields(Vnuc, source, bias))
h = HamiltonOperator(V)
```

Retain analytical composition via `local_fields` before quadrature, complementary to projected operator composition. Preserve specialized models' bohr coordinate convention and ordinary local callables' stripped native-grid coordinate convention, with explicit documentation. Provide a clear coordinate-unit option for ordinary user callables if practical without breaking existing behavior; never silently change their coordinate meaning. Preserve energy units and projection.

Make generic potential systems first-class: the benzene-like Gaussian well model has independently specified potential centers, parameters, and electron count. It need not use AtomsBase or Gaussian nuclear Coulomb sources. `HamiltonOperator` is the central solver entry point, with local-potential and atomic-system convenience layers delegating to it.

### 4.3 Charges, energies, guesses

Preserve `charge` (signed integer with positive cations), explicit `electron_count`, neutral default, consistency checks, and restrictions on unsupported odd/open-shell/periodic systems. Do not treat classical partial charges as nuclear charges. For arbitrary model potentials, allow explicit electron count independently of nuclei. For real AtomsBase systems, preserve electronic energy vs point-nuclear repulsion (added once), regardless of electron–nuclear smoothing; additional electronic sources must not silently add fictitious nuclear energies.

Preserve `CartesianGaussian`, `gaussian_orbitals`, and built-in guess generation. Preserve custom initial states and restart; see Part 5. More sophisticated automatic initial-state generation is future research. Improve `Base.show` for `NuclearPotential` showing geometry/model summary, total nuclear charge, units and resolved parameter information without dumping arrays.

---

## 5. Schrödinger, RHF and DFT solvers

### 5.1 Common entry points

Retain the existing names and algorithms. Standardize the Hamiltonian-based entry points:

```julia
result = eigensolve(H, 4; grid)                     # number of eigenstates
result = rhf(H, 6; grid)                            # number of electrons
result = dft(H, 6; grid, functional=:pbe)             # number of electrons
result = eigensolve(H, states)
result = rhf(H, orbitals)
result = dft(H, orbitals; functional=:pbe)
```

Retain convenient potential-based and AtomsBase-based calls. Keep the existing `electronic_structure` wrapper where useful; do not conflate single-electron Schrödinger and closed-shell many-electron occupation rules. `HamiltonOperator` supplies the one-electron Hamiltonian while RHF/DFT build mean-field contributions; do not add kinetic/Coulomb terms twice. MagneticHamiltonian and general compatible custom Hamiltonians should use the existing supported solver paths, not separate duplicate solvers. Retain matching kinetic/nonkinetic decomposition requirements for direct Green updates.

### 5.2 Initial states and initialization

Preserve the existing positional state/block form and add a common keyword:

```julia
result = rhf(H, 6; grid, initial_states=orbitals)
result2 = rhf(H, 6; grid, initial_states=result)
result3 = dft(H, 6; grid, functional=:pbe0,
              initial_states=result2)
```

Accept individual `QuantumState` or compatible collections where meaningful; derive occupied states from a previous result. Validate requested count, occupation, dimensions, grid/backend, number type, and units. Do not silently regrid, truncate/duplicate orbitals or mutate the supplied data. Cross-method restarts (HF -> DFT, GGA -> hybrid), small Hamiltonian/field changes and restart from a nonconverged approximate state are supported when compatible; retain or document relevant validity requirements.

Separate seeds from their preparation strategy:

- `initialization=:direct`: begin SCF from supplied or generated initial states.
- `initialization=:noninteracting`: first optimize the starting block in the given one-electron Hamiltonian.

Preserve current default numerical behavior for each existing entry path rather than silently introducing a new preparation algorithm (old integer and molecular entry points may differ). Explain and test those defaults. Retain/adapt `initialization_options` and explicit eigensolver seed methods. Migrate old `initial`, `initial_orbitals`, `seeds` usages with a clear migration table and unambiguous compatibility methods where practical. Do not introduce a mandatory initialization object.

### 5.3 Solver control

Keep direct keyword arguments (Option A). **Do not introduce a mandatory ConvergenceOptions type.** Preserve both bound-state updates (`:residual`, `:direct`) and restricted solver strategies (`:orbital_residual`, `:nested_scf`), as well as currently supported shift strategy (fixed/adaptive/orbital), damping, rotation and inner-solve controls. Do not silently change default algorithms. Preserve binding/exterior-energy checks, physical versus Helmholtz shift distinction (negative preconditioner shift is not an arbitrary change of physical energy zero), and positivity diagnostics.

Use consistent common keywords: `maxiter`, `energy_tol`, `residual_tol`, `subspace_tol` (rename `overlap_tol` to reflect principal-angle subspace change; provide migration alias with conflicting specifications rejected), `damping`, `shift`. `nothing` still disables the corresponding convergence criterion where supported. Document actual residual definition/units for each update algorithm; do not imply numerically different residuals are identical. Preserve `verbosity=0/1/2` and `io`.

### 5.4 DFT selection and functional helpers

Require explicit functional selection: named aliases (e.g. `:lda`, `:pbe`, `:pbe0`) or `XCFunctional(...)` and canonical Libxc identifiers. Preserve existing LDA/GGA/global hybrid scope and exact exchange fraction handling. Preserve public `evaluate_xc`, `xc_density`, `xc_energy`, `xc_operator`, `xc_metadata`, weak GGA treatment and derivative capability diagnostics. Keep supported type promotion and Libxc FP64 boundary explicit. Do not implement range-separated hybrids, meta-GGA, user-defined/native learning functionals or new Libxc derivative capabilities in this milestone.

### 5.5 Results and frozen operators

Retain specialized result types but add consistent public accessors for both generic and AtomsBase-wrapped calculations:

- `get_states(result)` — returned quantum states; occupied block for RHF/DFT.
- `orbital_energies(result)` — orbital eigenvalues / Ritz energies.
- `electronic_energy(result)`, `total_energy(result)` — where physically meaningful; retain units and separate classical terms. Do not invent a total electronic energy for a multi-candidate one-particle spectrum.
- `isconverged(result)` — consistent status query, keeping detailed method-specific status/diagnostics.
- Preserve energy decomposition, histories, iteration counts and direct access to relevant data; provide compatible access to the wrapped solver result.

Retain enough original Hamiltonian, functional and numerical settings to make restart and postprocessing reproducible (without unnecessarily duplicating large arrays or live mutable workspaces). In particular:

```julia
F = fock_operator(H, occupied)          # existing low-level
F = fock_operator(hf_result)            # new convenience
F = kohn_sham_operator(dft_result)
Fψ = F * ψ
```

These constructors represent a **frozen** solution/operator; use the correct snapshot, quadratures, occupation, backend, and XC configuration. No implicit new SCF. If the result lacks required metadata, diagnose rather than guessing; do not claim an unconverged result is converged. Preserve independent exchange/Coulomb operators and energy-component helpers.

Implement useful `Base.show` for result types: method, convergence/status, states and electron count, energy/units, residual, iterations, grid metric, number/storage type, relevant XC mode. Tests should exercise identical access for generic and atom-based results, explicit initial states, restart/cross-method restart, aliases, and frozen operator parity against the existing explicit construction.

---

## 6. GPU and computational resources

### 6.1 Storage/backend and transfers

Use the array type chosen on the grid (Part 1); retain KernelAbstractions and vendor-neutral portable kernels without a mandatory CUDA/AMDGPU dependency. No new HKQM-specific hardware framework or global device configuration. Specific device selection is the vendor package's responsibility.

Support explicit portable storage conversion for grids, `QuantumState`, fields (including CurrentField), and calculation results or their states. Preserve geometry and coordinate units and explicitly handle operator snapshots/functional handles when moving result data; don't copy a native Libxc handle to an incompatible context. No unintended full-array host transfers inside calculations. Existing host-side metadata, factor construction and small Ritz diagonalization are appropriate.

### 6.2 Explicit GPU offloading only

Distinguish CPU-resident, GPU-resident and CPU-resident with Green operations offloaded. Offloading is used **only if requested explicitly**, not an automatic fallback for low memory.

Target if implemented:
```julia
result = rhf(H, 20; grid=cpu_grid, green_array_type=ROCArray)
```

Preserve CPU orbital storage and transfer only the needed Green operands/results to a separately prepared device workspace. Offloading does not change the default XC mode (which follows main numerical storage). Reuse device factors/buffers and prove parity with all-CPU projected results. The explicit baseline route is desirable; the agreed milestone does not require optimized hybrid scheduling or a major offloading redesign. If a clean functional and validated baseline cannot be implemented without substantial extra work, document the deferred feature in the report rather than exposing a nonfunctional keyword or silently using CPU. Do not introduce automatic out-of-core, fallback, distributed or multi-GPU scheduling.

### 6.3 Memory controls — direct keywords, memory constants

Keep direct keyword options (Option A) and reuse existing specific batch/workspace controls; **no ResourceOptions requirement**. Standardize documented semantics for `workspace`, `batch_size`, `xc_batch_size`, `max_workspace_bytes` and any other existing scoped limits. Specify exactly what allocations are bounded; a workspace cap is not a guaranteed process/device memory cap. If a cap cannot fit an indivisible required buffer, explain the minimum and fail clearly rather than silently exceed it. Batching must not change the mathematical method.

Define shared numerical byte-count constants available by explicit import from HKQM. These are plain integers, not Unitful units or strings.

```julia
const kB  = Int64(10)^3
const MB  = Int64(10)^6
const GB  = Int64(10)^9
const TB  = Int64(10)^12
const KiB = Int64(2)^10
const MiB = Int64(2)^20
const GiB = Int64(2)^30
const TiB = Int64(2)^40
```

```julia
using HKQM: MiB, GiB
result = dft(H, 20; grid, functional=:pbe,
             max_workspace_bytes=1.5GiB,
             xc_batch_size=128)
```

Expose these from a common package location without polluting unrelated namespaces or shadowing Unitful's bel unit. Preserve plain integer bytes and `nothing` for no explicit cap; accept positive finite fractional quantities such as `1.5GiB` by converting to integer bytes internally (round down if a fractional byte occurs, so the requested limit is not exceeded; reject nonpositive, nonfinite, overflowing or invalid limits). Test decimal vs binary constants, fractional value, invalid inputs and bounds. String parsing and custom Unitful units are unnecessary.

Improve the existing `estimate_execution_bytes` into a callable public memory diagnostic (e.g. `estimate_memory(grid; electron_count=20, method=:rhf)` convenience). Report estimated logical array bytes for grid/kernel factors, resident orbitals, Green scratch, local/XC/solver scratch, and total; separate host/device numbers where relevant, indicate assumptions and headroom. Present human-readable sizes. Do not report logical estimated bytes as measured GPU runtime/pool/device-wide peaks. Full global memory policy remains deferred.

### 6.4 Workspace reuse, execution and numerical precision

Keep public `GreenWorkspace(grid, source)`, local potential/XC workspace interfaces and independent scratch for concurrent calls. Keep sequential scheduling as the default following Milestone 6 results. Preserve intentionally configurable batching and test parity across batch sizes. Do not enable experimental converted-factor caches, tasks or scheduling by default without evidence.

Number type remains set on grid/state. Investigate the observed large-grid FP32 overlap/dot accumulation problem (Milestone 6, 128³ pilot): compare stable weighted reductions or higher precision accumulation, especially in metric inner products and orthonormality checks. If a small validated fix is appropriate, implement and regression-test; do not introduce a global mixed-precision policy, silently promote all device storage, or require unvalidated FP64 hardware support. Record the scope and limitations of Float32/64, complex and supported AD; do not imply full SCF for unsupported number types.

### 6.5 Libxc backend policy — explicit decision

Default Libxc backend follows the main numerical array type:

| Storage | Default |
|---|---|
| Array | CPU native Libxc |
| ROCArray | Native HIP Libxc |
| CuArray | Native CUDA Libxc |

A standard functional selector with a GPU grid selects the native device path. Preserve the existing explicit `LibxcLibrary(path; prototype, interop)` configuration and device/context validation. Use the supported library from the configured backend. If native XC is unavailable, give an actionable diagnostic (appropriate compatible library, setup or explicit staged option); **never fall back silently to staged execution or CPU**.

Staging only when the user explicitly asks:

```julia
functional = XCFunctional(:pbe; mode=:staged)
result = dft(H, 20; grid=gpu_grid, functional)
```

Retain explicit native configuration and cleanup of handles. Preserve actual supported derivatives, FP64 Libxc boundary, density/sigma transfers in staged mode, weak projection on the chosen main backend, and metadata. For main CPU storage with GPU Green offloading, default XC stays CPU. Verify device/context ownership and synchronization. Report resolved mode/backend in results and errors.

Run CPU tests without GPU packages. Run opt-in GPU tests for available hardware with scalar indexing disabled, including staged/native XC mode selection and missing-library diagnostics, and storage transfers. Explicitly record any hardware, driver, native Libxc or optional package limitations; NVIDIA validation and full large-grid SCF may still be pending. Do not claim GPU validation unless actually run.

---

## 7. General properties and magnetic currents

### 7.1 Spatial properties and operator-based expectation values

Provide the following common interface for appropriate states/fields/results:
```julia
ρ = electron_density(result)              # ScalarField
qρ = charge_density(result)               # ScalarField
g = gradient(ρ)                          # VectorField
d = divergence(g)                        # ScalarField
c = curl(g)                              # VectorField
N = integrate(ρ)
value = expectation(O, ψ)
value_total = expectation(O, result)
```

Include the physical occupation factors in electron number density ρ = Σ_i f_i |ψ_i|², including factor two for occupied restricted spatial orbitals and the appropriate single-state convention. Ensure normalization and coordinate units imply correct integrated electron number; avoid multiplying by the wrong native length scale. Charge density includes signed electron charge. Distinguish existing internal `density_operator(occupied)` convention (spatial orbital density sum without factor two), pointwise sampled fields and Galerkin-projected products; preserve internal discrete HF/DFT functional conventions and document representation choices. Do not silently change HF energies by migrating density types. Keep access to appropriate projected products and metric integration. Provide gradient/divergence/curl using validated FE machinery, document trace/weak/nodal conventions and boundary limitations.

`expectation(O, ψ)` should delegate to the metric-aware `braket(ψ, O*ψ)` for a normalized state, with documented normalization assumption (or explicit normalization behavior). Result-based additive one-electron expectation sums occupation-weighted individual values. Preserve general algebra and don't conflate an arbitrary observable with many-particle energy. Test analytic fields, electron count, signed charge, complex states and metric-aware expectation parity.

### 7.2 Magnetic Hamiltonian and response

Preserve the modern sign convention and general vector potential:
H[A] = (p − qA)²/(2m) + V, with electron q=−e. A uniform field gives A = B×(r−origin)/2. Preserve arbitrary analytical real vector potentials including nonzero divergence and unit conventions (modern MagneticHamiltonian callables receive bohr regardless of grid units).

```julia
A = uniform_vector_potential((0u"T", 0u"T", 1u"T"))
H = MagneticHamiltonian(h, grid, A)
H = MagneticHamiltonian(h, grid;
    magnetic_field=(0u"T", 0u"T", 1u"T"),
    origin=(0,0,0))
```

Accept callable, compatible VectorField and component arrays. Preserve existing sampled/snapshotted field, weak magnetic kinetic implementation, exact/lumped and gauge tests, finite-field eigensolve/RHF/DFT support. Convenience constructor delegates to existing arbitrary-A machinery.

Distinguish finite-field charge current from derivative current response. Preserve explicit low-level functions:
```julia
j = current_density(H, finite_result)
resp = uniform_magnetic_response(h, reference;
    direction=(0,0,1), iterations=100, shift=-5, damping=.7)
jB = current_response(resp)
resp = uniform_magnetic_response(reference;
    direction=(0,0,1), iterations=100, shift=-5, damping=.7)
```

Result-based response overload should recover original Hamiltonian, converged reference, functional, relevant mass/quadrature/interaction/tail choices, and compatible numerical settings. Diagnose missing metadata or inconsistent reference (including a nonzero reference field needing convergence at that field); allow documented explicit overrides. Preserve general `magnetic_response(h,ref,A,λ₀)`, `cartesian_magnetic_response`, `combine_currents`, `response_states`, `response_energy`. Preserve parameter scale and magnitude of perturbation direction, sequential Cartesian columns, and explicit fixed iteration count; do not claim a converged derivative merely because the zero-field reference converged. Expose both primal/tangent residuals and history. No new self-consistent response method or automatic iteration differentiation is required.

### 7.3 CurrentField and contribution selection

Keep `CurrentField`, interoperable with `VectorField` (shared abstract API and/or wrapper; do not attempt to subtype a concrete struct). Preserve actual vector components, grid, physical scale/units, magnetic perturbation direction/scale, orbital selection and decomposition metadata when available. External real nodal component data remains a first-class input for comparisons with other programs. Preserve explicit field conversion between devices and number types. Do not require AtomsBase for magnetic properties.

Keep `current_density` and `current_response` contribution selection:
```julia
j  = current_response(resp)
jp = current_response(resp; component=:paramagnetic)
jd = current_response(resp; component=:diamagnetic)
j1 = current_response(resp; orbital=1)
js = current_response(resp; orbital=[1,2,3])
```

Add selected groups of orbitals (list/range, validate indices and duplicates). Sum their actual occupation-weighted contributions; avoid computing or storing unnecessary contributions when practical. Preserve existing `component` semantics and test total = sum of components and orbital contributions.

Paramagnetic/diamagnetic are terms in the current expression and individually gauge dependent. Individual occupied-orbital currents depend on the chosen orbital representation. Diatropic/paratropic refer instead to local circulation about an axis; do not conflate these two decompositions.

```julia
jφ = azimuthal_current(j, (0,0,1); center=(0,0,0))
dia, para = split_circulation(j; axis=(0,0,1), center=(0,0,0))
```

Return signed azimuthal ScalarFields (negative = locally diatropic, positive = locally paratropic for axis parallel to physical field/perturbation). Preserve physical units, handle zero on the axis, and allow explicit axis/center. Axis can default to known field/response direction; otherwise require an explicit direction rather than guessing a physical field. The toroidal/poloidal decomposition is distinct. The local sign split is not a decomposition into independently divergence-free current systems.

### 7.4 Current integration — Option A only

Preserve existing finite-element face integration with low-level axis, face index, transverse element selections, and normal sign. Add convenience using physical coordinates:
```julia
I = current_flux(j;
    axis=:y, position=0u"bohr",
    ranges=((0u"bohr", 8u"bohr"), (-6u"bohr", 6u"bohr")))
```

Map requested coordinate and transverse bounds to existing element boundaries/faces, with appropriate scale-aware floating-point matching tolerance and clear errors for noncoincident requests. No nearest-face snapping, interpolation, or silent movement of integration surfaces. Preserve transverse axis order, sign, units (finite current or current per applied field), and shared trace quadrature. Provide net/positive/negative flux contributions with consistent normal orientation (e.g. a keyword or component result); integrate signed normal flux rather than confusing it with azimuthal tropicity. Document that sign-splitting quadrature may require resolution. Test plane orientation, partial rectangular ranges, boundaries, sign reversal, analytic constant/linear fields, unit conversion and rejection of off-face requests.

Preserve `current_divergence`, `current_continuity`, `orbital_magnetic_moment`, `magnetizability`, `combine_currents`, low-level diagnostics and relevant response scale metadata. Add useful CurrentField/response displays without dumping arrays. Preserve existing magnetic physics/AD tests and rerun them after the field and kernel migrations.

**Defer** arbitrary plane interpolation/integration and a new toroidal–poloidal decomposition. Reserve a future design such as `toroidal_poloidal(j; axis, center)` but do not expose a placeholder as working functionality. The later implementation should be based on the modern Poisson machinery rather than the old legacy solver.

---

## 8. Makie visualization and ParaView export

### 8.1 Dependency and extension policy

Use **Makie.jl as a weak dependency**, with a Julia package extension such as `ext/HKQMMakieExt.jl`. Base HKQM must load and perform science/export without loading Makie, GLMakie, CairoMakie or WGLMakie. Declare extension entry-point function bindings in the core package as needed; provide a useful missing-Makie diagnostic. Backend choice belongs to the caller: GLMakie (interactive desktop), WGLMakie (notebooks/browser), CairoMakie (static figures). Never hardcode CairoMakie in the extension. Move useful existing example routines into the extension; examples become clients of public APIs.

### 8.2 Plotting interface

Provide allocating and mutating plotting functions using ordinary Makie composition and attributes:
```julia
using HKQM
using GLMakie

plot_grid(grid)
plot_wave_function(ψ; mode=:isosurface, component=:real)
plot_scalar_field(electron_density(result))
plot_vector_field(gradient(electron_density(result)))
fig, ax, p = plot_current(j; mode=:arrows, plane=:xy,
                          position=0u"bohr")
plot_current!(ax, orbital_current)
```

Provide analogous bang forms for applicable grid/scalar/wave/vector plot functions. Return Makie-compatible objects (figure/axis/main plot or a documented Makie FigureAxisPlot-like result; mutating form returns plot handle). Support passing standard plotting attributes, axis labels, color range, colormap and composition with other plots. Implement Makie recipes where useful; avoid inventing a second plotting framework.

- Grid: plot actual element boundaries/nodes in an informative slice/overview.
- `QuantumState` visualization: real, imaginary, magnitude, magnitude squared and phase selections; do not silently discard imaginary coefficients. Slices and isosurfaces are primary. Volume rendering can be included if straightforward with Makie and a supported backend, not a blocker for this milestone.
- `ScalarField`: slices, contours/heatmaps and isosurfaces; correct units, signed and unsigned color semantics.
- `VectorField`/CurrentField: 2D and 3D arrows, streamlines (at least usable 2D, extend to 3D when straightforward), signed circulation coloring where appropriate.

```julia
plot_current(j; mode=:streamlines, plane=:xy)
plot_current(j; mode=:arrows, dimension=3)
plot_current(resp; orbital=[1,2,3], component=:paramagnetic)
plot_current(resp; circulation=:diatropic)
plot_current(j; system=molecule)     # optional atom overlay
```

Selections on magnetic results must delegate to Part 7 field calculation/decomposition, not new plotting-specific physics; no hidden SCF/response solve. Include optional geometry or explicit Gaussian potential-center overlays without requiring atoms or inventing bonds. Report axis/center used for signed circulation. Keep figure appearance customizable so later tuning does not require API changes.

### 8.3 Spatial sampling and plotting correctness

Respect native nonuniform Cartesian Lobatto coordinates; no implied uniform spacing or swapped axes. Use physical coordinate units and specify actual slice location. Provide coordinate-based plane selection (xy/xz/yz), retain a low-level index selection if useful, and document whether selecting an existing node or interpolating. If nearest plotting slices are supported, label the actual plane; this is display-only, not the numerical integration behavior from Part 7. Streamlines require a callable interpolated field; simple correct interpolation on actual coordinates is fine (e.g. local piecewise-linear interpolation for visualization). Never treat it as a new FE quadrature or modify scientific field arrays.

Separate computational grid resolution, visual sampling, and rendered image size. Retain `stride` and allow optional automatic display decimation. Scalar background can use full-resolution slice independently of vector decimation. For vector plots, distinguish direction-only normalization from magnitude-scaled glyphs; document chosen default and make it configurable. Handle zero/nonfinite data appropriately with diagnostics, and include units/physical scale where applicable. When plotting device data, copy only required slices/decimated arrays or explicit necessary fields to host, never mutate the original or silently change its precision/model. Avoid huge default 3D glyph arrays.

**Priority:** intended interfaces, scientifically correct geometry, values and usability. Optimal glyph scale, density of streamlines, contour/isosurface thresholds, colors, and publication-quality layouts are later experimentation/tuning, not acceptance blockers.

### 8.4 ParaView / VTK export

Make a general exporter accessible without Makie. Prefer WriteVTK.jl as an ordinary export dependency rather than expanding the current bespoke ASCII XML writer. Use VTK rectilinear grid (.vtr) for the actual nonuniform axes, with binary output and optional compression through the standard library. If the package/API needs a different filename convention, document it and return the actual path(s).

```julia
export_vtk("benzene.vtr", j)
export_vtk("benzene.vtr"; fields=(
    density=electron_density(result),
    current=j,
    diamagnetic=jd,
    paramagnetic=jp,
    circulation=jφ))
```

Support ScalarField, VectorField, CurrentField, QuantumState and selected compatible raw arrays where useful. Export named point-data on the same validated grid; reject incompatible grids or arrays rather than resampling implicitly. Keep xyz component order and x-fastest storage consistent with VTK reader expectations. Export complex states as separately named real and imaginary arrays (optional explicitly selected derived quantities); do not silently discard imaginary parts. Preserve numeric values, physical units and scales, and metadata describing coordinate units, vector component ordering, response vs finite field, direction/parameter scale, orbitals/decomposition and any other supplied labels. Metadata may be VTK field data and/or a machine-readable companion file; keep legacy metadata reader needs in mind. If values are stored in native atomic/numerical units, record the conversion unambiguously; do not label them as converted physical values without doing the conversion.

Export all requested original nodal points by default, not the plot decimation. Device export is an explicit I/O host boundary; avoid excessive copies for large fields. Keep `examples/current-export.jl` as a migration/example client or wrapper; avoid duplicating export implementation. VTK visualization interpolation is not equivalent to exact Galerkin integration; document this limitation.

### 8.5 Tests and examples

- Verify HKQM works without Makie; optional headless tests with CairoMakie; test package-extension loading, returned plot handles, correct data axes and orientation, units and complex components, field/response contribution selection, custom plot attributes and mutating composition.
- Use known analytic scalar/vector fields and manufactured ring-like currents (e.g. rotational Gaussian) on nonuniform grids, with asymmetric test functions to catch swapped axes and incorrect signs.
- Include at least one visualization/export smoke demonstration with a grid containing approximately 64³ or more **unique nodes** (65³ is fine for shared Lobatto endpoints), without requiring an expensive SCF run. Verify plot sampling and VTK preservation of the actual original data. A small analytical/manufactured test is not a scientific benzene result.
- Verify VTK reading with an independent reader (reuse/improve existing validator) and compare coordinates, shape, vector orientation/values, complex representation and scale/metadata. Where feasible open in ParaView and exercise Slice, Glyph, Stream Tracer; distinguish independent reader validation from GUI validation.
- Document and run interactive smoke checks with GLMakie and WGLMakie where available. Do not claim visual/interactive validation when the environment cannot run it. Headless output should be reproducible.
- Update the six-center Gaussian ring example to use the intended new API and enable user-selected grid resolution. Make it easy for the author to run their own calculations. Do not spend this milestone optimizing physical results or producing definitive benzene comparisons.

---

## 9. Documentation, migration, and validation

Update API documentation and runnable examples as the interface changes. In particular:

1. Provide a quick-start covering automatic and manual grids, `npoints` vs `degree`, number/storage types, and exact vs lumped.
2. Provide explicit runnable examples distinguishing `ScalarField`, `ScalarOperator`, `LocalPotential` and projected versus pointwise multiplication, including metric-aware operator algebra.
3. Explain unprojected Galerkin loads, mass projection and kernel normalization; give old-to-new function migration guidance, with accurate unit conventions.
4. Show AtomsBase and arbitrary Hamiltonian/potential workflows, supported electronic models, custom/restart states, result accessors, frozen operators and consistent solver controls.
5. Explain memory limits and estimates, memory constants, native vs explicitly staged Libxc, explicit offloading and hardware validation status. Document scope of supported numerical types/AD and remaining limitations.
6. Show finite-field versus zero-field response, parameter/gauge convention, occupation, current selection, coordinate-face integration, and the difference between para/dia magnetic vs para/dia tropic.
7. Replace obsolete include-script visualization instructions with extension usage, scalar/vector/current examples, geometry overlays and ParaView export. Explain resolution and interpolation limitations.
8. Provide a migration table for changed public names/defaults/semantics; remove or clearly flag obsolete legacy examples/documentation that would mislead users. Preserve legacy access only when needed during migration; complete legacy retirement is separate release work.

The **subsequent pre-v0.3 documentation milestone** must document the methodological changes relative to the old Fortran code in depth, especially new numerical integration/Green's-function Galerkin machinery, basis and tensor conventions, quadrature and mass projection, kernel/auxiliary integration and accuracy, and explain which changes are methodological versus implementation/backend changes. This is important groundwork for the planned methodology paper. During Milestone 8 keep the relevant technical docs correct and record methodological differences and evidence for that later write-up; do not attempt to finish the article or perform its production benchmarks now.

### Final acceptance and reporting checklist

- [ ] All agreed public APIs and convenience paths in Parts 1–8 work or are explicitly documented as deferred where scope above permits; no conflicting conventions or silent fallbacks.
- [ ] Full existing default CPU suite passes with migrated calls, plus focused tests for new APIs. Preserve or explain numerical results, accuracy tests, and changes caused solely by the new exact mass default. Test explicit lumped cases as well.
- [ ] Grid constructors/conversion, field/operator algebra, Green load vs projection, kernel normalization, and physical units verified.
- [ ] Schrödinger, RHF and DFT with explicit Hamiltonians and atomic systems; initial states and restart/cross-method, converged operator extraction, density/occupation, convergence displays tested.
- [ ] Memory constants and scoped allocation options tested; estimates identify limitations; CPU-only default import still works.
- [ ] Available GPU validation (including native/staged mode behavior, transfer, optional magnetic/AD tests); document precise hardware/backend/type/test coverage and any cases not run. No fabricated timings or results.
- [ ] Magnetic sign/gauge/response regression tests, component/orbital sums, face flux and unit tests pass; no regression from field and Galerkin changes.
- [ ] Makie weak dependency isolation, intended plotting functions, at least one approximately 64³ demonstration with real numerical data (manufactured is acceptable), independent VTK reader verification; backend smoke tests where possible.
- [ ] Updated docs and runnable examples, migration table, and concise implementation/validation report with commit IDs, testing commands/assertion counts, known limitations and remaining work.

### Explicitly out of scope

New SCF algorithms/DIIS, general open-shell or periodic solvers, advanced initial guesses, new XC functional families or learned functionals, new nuclear potential research, multi-GPU/distributed/out-of-core automatic scheduling, globally guaranteed memory caps, general mixed precision/tuning, arbitrary current integration planes, rewritten toroidal/poloidal decomposition, optimized plotting defaults, definitive high-resolution Gaussian ring calculations, and quantitative comparison to literature benzene currents.

The six-center Gaussian model is an important future demonstration of HKQM's capabilities, not the primary contribution of the planned paper. After v0.3, the author plans to run the proper accuracy/convergence studies, compare currents with Dage Sundholm's work and report back regarding readiness to write the scientific article.

