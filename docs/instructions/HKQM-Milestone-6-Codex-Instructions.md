# HKQM.jl — Milestone 6: vendor-independent GPU electronic structure

## 1. Objective and starting point

Implement GPU execution for the new numerical electronic-structure framework developed in Milestones 1–5. The immediate scientific objective is practical spin-restricted electronic-structure calculations on a single GPU, including HF, LDA/GGA and global hybrid DFT. Preserve the existing numerical methods, accuracy conventions, CPU capabilities and differentiable XC implementation. Provide the infrastructure needed for the following magnetic-field/current milestone.

The general-purpose Helmholtz and Poisson solvers are useful outside quantum mechanics; preserve their original separation from quantum-specific functionality. **Generality should follow the mathematics, not be imposed at the expense of application-specific performance.** Implement an operation at its natural level of abstraction. Specialize where knowledge of orbitals, symmetry, occupation, exchange, or XC enables a real benefit.

Repository: https://github.com/tjjarvinen/HKQM.jl

Milestone 5 was merged to master as PR #135 (commit `1a3a45a17733f137cf9ee878f6439f12991be2db`). Use the actual current merged master, including newer commits if present; honor the maintainer's requested branch. Inspect repository instructions, status, package dependencies, tests, CI and documentation first. Work on a new development branch if appropriate; do not merge to master or remove unrelated work.

Inspect at least:

- `src/submodules/HelmholtzKernel/`: basis/grid, high-precision kernel construction, operator application, quadrature, integration and existing workspaces. In particular inspect the actual separable contractions and integral-kernel paths; `newkernels.jl` contains BigFloat kernel construction.
- `src/submodules/QuantumSystem/`: states, operators, Galerkin methods, mass projection, local potential application, solvers, electronic structure, HF, isolated systems, and XC. In the M5 layout, `xc-functional.jl` has CPU-specific collection and Vector dispatch; `xc-galerkin.jl` has element-local CPU buffers and per-element XC evaluation.
- Legacy GPU-capable code, particularly `src/tensors.jl`, `src/states.jl`, `src/operators.jl`, `src/accuracytests.jl`, existing extensions and associated tests. Identify whether the maintainer's handwritten GPU tensor transformations can be reused or adapted. Do not route the new framework through the legacy physical solver.
- Current M1–M5 numerical and benchmark documentation, tests, examples and benchmark scripts. Use actual filenames and APIs rather than assuming old names are still current.
- The installed Julia version, KernelAbstractions and generic array interface, Libxc.jl and linked C-library capability. Inspect actual dependency versions and interfaces before implementation.

Run and record the ordinary CPU test suite before changes when practical. M5 reported 1,044 passing assertions in its default configuration, but use the actual checkout as the baseline. Some physical benchmark systems were difficult to converge in M4/M5; do not treat GPU support as a general solution to these pre-existing SCF limitations.

## 2. Scope

### 2.1 Required

1. Hardware-independent single-device execution using generic Julia array operations and KernelAbstractions.jl where custom parallel kernels are appropriate.
2. General-purpose GPU Helmholtz/Poisson operators, with accurate CPU construction of analytical kernel factors and device-side application; real and complex sources, exact and lumped metrics, and standalone accuracy testing.
3. GPU-compatible integration, spatial derivatives, metric inner products and norms, exact/lumped mass apply/solve, element interpolation, weak assembly and local potential actions.
4. Complete GPU execution of the existing bound-state Schrödinger solver, restricted Hartree–Fock and spin-restricted DFT, with basic Schrödinger validation and electronic structure as the main scientific focus.
5. Native GPU Libxc for supported LDA, GGA and global hybrid functionals, with a clearly selected CPU Libxc staging alternative.
6. FP32, FP64, ComplexF32 and ComplexF64. First-order ForwardDiff on GPU for numerical operators and relevant fixed-state energy/operator operations, including complex physical perturbations. Preserve existing CPU nested AD, and explicit XC derivatives through third order where supported.
7. Preallocated workspaces, sound device residency and allocation behavior; experimental batching/blocking/caching, a callable memory estimate and measured memory/performance results. Defer the stable public memory management interface.
8. Selectable GPU tests on AMD and NVIDIA, default CPU-only tests requiring neither GPU hardware nor vendor packages. Document actual validation status.
9. Reproducible benchmarks, examples and a milestone report.

### 2.2 Explicitly out of scope

- Magnetic perturbations, vector potentials, current density and magnetic response themselves (M7).
- Full differentiation of converged SCF, implicit response, reverse-mode AD rules as a deliverable, mandatory nested GPU AD, and derivatives of grid geometry or basis construction.
- Vendor-specific implementations or extensions in HKQM; custom GPU BLAS/GEMM implementation; multi-GPU and distributed GPU execution.
- Fully out-of-core orbital or spatial-field calculations, disk-backed execution, automatic optimal device memory discovery, stable public memory policy/planning API, and guarantees about total GPU-driver memory.
- New XC families, spin polarization, range-separated hybrids, meta-GGA, pseudopotentials, new nuclear potential models, new SCF/initialization algorithms, adaptive grids, bubbles–cubes or additional boundary condition research.
- Extensive new research into general multidimensional Schrödinger equation applications or other PDEs. Keep the numerical solver general where natural; exercise its existing standalone use cases.
- Removal of legacy code or the complete v0.3 documentation overhaul. These belong after GPU and magnetic milestones.

## 3. Architectural principles and device interface

### 3.1 Vendor independence

- HKQM implementation must not import CUDA.jl, AMDGPU.jl, call their APIs, or introduce vendor-specific extensions—even for setup, allocation, synchronization or Libxc interoperability. Existing legacy code is a separate concern; do not add new vendor dependencies to the new framework.
- Prefer generic Julia `LinearAlgebra.mul!`, `similar`, `copyto!`, reshape, views where supported, in-place broadcasting, reductions, and generic array interfaces. Use KernelAbstractions.jl for custom kernels and backend selection, and Adapt.jl where adapting nested numerical objects is appropriate.
- Vendor array packages can be used by the caller and can dispatch generic BLAS operations to their own optimized implementations. Vendor packages and direct device diagnostics may be used in opt-in test/benchmark tooling and examples, not required package dependencies.
- Decide how execution backend/storage is selected by following existing API conventions. Prefer a user-supplied array type, allocator/array prototype or generic backend rather than a vendor symbol. Preserve CPU defaults and existing supported calls. The examples below are illustrative—not a demand to freeze new public API spelling.
- Keep host-only grid descriptors, units, scalar parameters, iteration bookkeeping and small metadata on the host. Adapt numerical operators, factors and workspaces as needed; do not blindly adapt everything. Detect incompatible device/precision/shape combinations and report useful errors rather than silently making a CPU calculation.
- Reuse the same mathematics and high-level implementations for CPU/GPU. A backend-appropriate implementation of an operation is permitted where necessary, particularly for performance; avoid duplicate solvers and unnecessary abstractions.
- Preserve the existing submodule boundaries. `HelmholtzKernel` must not depend on `QuantumSystem`. General integration, contractions, differentiation, assembly primitives and PDE solving should not require knowledge of orbitals. Quantum-specific fusion, exchange symmetry, orbital/SCF caches, etc. belong at their natural higher level.

### 3.2 Data residency and workspaces

Design for large numerical arrays resident on the selected device throughout a calculation. Transfer grids' numerical factors, initial orbitals and frozen local fields during setup. Small scalar diagnostics, projected orbital-space matrices, CPU kernel construction and explicitly requested CPU Libxc staging are acceptable. Avoid hidden round trips of full fields during operator applications or SCF.

Use reusable typed workspaces with clear ownership and lifetimes. Allocate on the same backend as the numerical arrays. Distinguish immutable/reusable plans from mutable scratch; prevent concurrent calls from racing on shared scratch. Use per-lane/per-task scratch only when concurrent work actually occurs. Cache keys must include the relevant grid, quadrature, metric, precision, backend, and parameters. Do not reuse stale operator data.

Ensure interpolation/assembly can handle existing anisotropic/nonuniform elements and shared Lobatto degrees of freedom. Retain the existing unit convention; do not put CPU-only Unitful objects or arbitrary host structures into device kernels unnecessarily. Verify that generic array operations really dispatch to the device (including wrapped views and reshapes). Do not rely on scalar indexing into GPU arrays.

## 4. General numerical tensor operations

### 4.1 Separable transformations

Use the maintainer's handwritten transformation approach as the baseline, not a mandatory TensorOperations.jl dependency. Inspect and adapt the legacy implementation where useful. Build or generalize shared low-level primitives for applying a matrix along one tensor axis and applying a separable transformation, with preallocated result and scratch storage.

For example, schematically:

```julia
# Illustrative internal interface; choose names to fit existing code
workspace = TensorWorkspace(source, Ax, Ay, Az)
tensor_transform!(destination, source, Ax, Ay, Az, workspace)
```

For a tensor f with axes (a,b,c),

$$
u_{ijk}=\sum_{abc} A_{ia}B_{jb}C_{kc} f_{abc}.
$$

Realize the operation using successive matrix multiplications, preferably `mul!` on suitable matrix views/reshapes. Use preallocated permutation buffers when layout changes are necessary; use `permutedims!` or portable kernels where appropriate. Avoid allocating new temporary arrays per contraction or Green's quadrature point. Two alternating scratch buffers may suffice for some layouts; benchmark actual layout/size requirements and allow more when needed. Accumulate the final contribution directly when supported by the BLAS alpha/beta interface or a cheap device-side update. Explicitly document aliasing and supported input layout.

For cubic grid size N, one global-axis contraction resembles an N×N times N×N² multiplication (about 2N⁴ FLOPs). Large contractions already provide substantial work for optimized GEMM. They are not necessarily bandwidth bound; permutation and elementwise passes may be. **Do not parallelize across quadrature points or orbitals merely because a GPU is used.** Start with sequential quadrature contributions, reusable scratch and library GEMM scheduling. Benchmark additional concurrency only for underutilized workloads; avoid oversubscription and unnecessary launches/scratch on large grids.

Use specialized kernels for non-BLAS tasks where useful: packing/unpacking, assembly, element batching, reductions, or layout/fusion when justified. Support rectangular/anisotropic transformations, transposed/adjoint factors and nontrivial element shapes. Real matrices acting on complex arrays may need explicit conversion/caching to a compatible homogeneous type or separate real/imaginary contractions; choose a measured approach that does not allocate per application and does not lose imaginary values.

Consider TensorOperations.jl only as an optional reference/benchmark if practical. Do not replace faster handwritten routines simply for its existing ChainRules. Preserve a clear mathematical forward primitive and a way to apply the adjoint, enabling future custom rules. With constant A,B,C the Euclidean pullback to f is the separable transformation with adjoint matrices; physical metric adjoints are a separate issue. Full ChainRules/reverse-mode implementation is deferred.

### 4.2 Integration, mass and spatial operators

Make existing basis/grid operations GPU-capable without changing their discretization. Cover:

- Integration, metric inner product, norm, overlap and normalization; real and complex conjugation handled correctly.
- Derivative matrix application along all Cartesian directions and any existing kinetic/Laplacian operator required by the solvers.
- Exact mass application and inverse via separable one-dimensional factors/solves. Factorize appropriate fixed matrices during setup; use generic supported linear algebra and device-resident numerical factors. Do not form global dense mass matrices or invert them as a shortcut. If a necessary factor solve is unsupported by a generic GPU path, implement a portable method and validate it.
- Lumped mass application and inverse by appropriate weight scaling.
- Element interpolation, product projections and transpose/backprojection, followed by shared-node assembly and the correct active mass projection.
- Local nuclear and other scalar potential actions.

Port or generalize the existing weak-form local Galerkin paths. When cells overlap, ensure parallel writes are race-free: node-centric gather, separate cell loads followed by reduction, coloring, or another validated approach. Do not require atomics on complex or dual numbers. Avoid full global dense matrices; tiny dense independent checks are fine. Keep CPU high-precision rule and nuclear field construction where appropriate, upload the numerical fields/rules once; do not recalculate unchanged fields during solver iterations.

## 5. GPU Helmholtz and Poisson solvers

Implement the general-purpose Green's operator application independently of the electronic-structure layer. The established separable Gaussian sum takes the schematic form

$$
G[f]\approx\sum_q w_q\,(A_z^{(q)}\otimes A_y^{(q)}\otimes A_x^{(q)}) f,
$$

with the actual normalization, Galerkin factors, quadrature, metric, source conventions and parameter-dependent weights of the merged implementation. This schematic expression is not an instruction to replace or renormalize it.

- Keep analytical Gaussian-integral/moment construction, high-precision BigFloat polynomial calculations and grid factors on CPU. Continue to use the established numerical stability/precision strategy even for GPU calculations. Convert completed factors to the appropriate storage type and transfer them during setup or through a controlled cache.
- Support both exact and lumped paths; preserve metric symmetry/positivity and existing kernel conventions. Implement device-side Green's application and mass solve using the shared contractions and scratch.
- Preserve parameter dependence of Helmholtz operators, including changes in negative-energy shifts during the bound-state iteration. Reuse fixed Gaussian factors when valid, update parameter-dependent coefficients or factors as needed. Do not freeze kappa dependence to obtain GPU speed; do not rebuild large invariant factors in each iteration. Record necessary setup/reconstruction/transfers honestly.
- Support complex sources, including pair densities for exchange; do not inadvertently project to real.
- Preserve the existing standalone numerical accuracy-test functionality. Provide GPU tests that compare the same discretization and exact/lumped conventions against CPU, along with existing analytical/manufactured Gaussian, screened or other reference cases as applicable.
- No new claim about arbitrary boundary conditions, positive-energy/outgoing Helmholtz solutions, dimensions or alternative PDE physics. Retain currently supported mathematical domain.

## 6. Memory and execution experiments (not a stable public policy)

The maintainer explicitly wants **testing first, interface later**. Do not commit to a public MemoryPolicy, string-valued limits, named presets, a planning API or an automatic vendor-specific device-memory query. An internal/experimental configuration struct with simple integer limits/batch sizes is appropriate for experiments. Keep the design revisable.

### Required baseline

- Reuse scratch across contractions, quadrature terms, orbital applications and solver iterations. Evaluate contributions sequentially where appropriate; do not store all intermediate contributions.
- Avoid O(Nocc²) full-grid storage of exchange pair fields. Process pairs/targets with bounded scratch and accumulate; exploit symmetry only with the correct complex/occupation conventions.
- Reuse invariant kernel factors, metric factors and appropriate local/XC workspaces. Avoid unbounded caches and unintended copies/backing storage retention.
- Allow bounded batches of element-local Galerkin/XC work.
- Provide a callable or script-accessible logical allocation estimate before running expensive workloads. Break down persistent fields/orbitals, kernel factors, scratch, XC, and solver history. Distinguish estimated HKQM-owned allocation from observed peak memory, driver memory, allocator pool/reserved memory, and external BLAS/Libxc workspaces. Include headroom; do not claim a hard device memory cap. If an experimental requested budget is impossible for the chosen strategy, report it rather than silently selecting CPU or changing accuracy.
- Review allocation and synchronization behavior; a memory profiler or vendor diagnostics may be used in benchmark-only code.

### Experiments guided by measured need

1. Small-system GPU utilization: compare one Green's quadrature term/orbital at a time against multiple independent workloads. Test the trade-off in launch overhead, throughput and peak storage. Use vendor-independent execution in package code; do not write vendor batched GEMM wrappers. If an additional generic batching implementation does not improve the tested cases, retain the simple path and report results.
2. Large systems fitting in device memory: rely on library GEMM internal tiling and sequential reusable workspace. Compare useful permutations/layout choices.
3. Memory-limited cases: evaluate bounded orbital, element and/or quadrature batches; cache kernel factors on host and transfer blocks if appropriate and beneficial. Optionally test splitting independent columns of a reshaped multiplication, U_j=A F_j, to reduce temporary storage. If the entire input/output field cannot reside on device, subsequent axis contractions require more elaborate out-of-core rearrangement: explicitly defer that problem. Do not imply that column blocking alone solves it.
4. XC: compare batch sizes and, when warranted, caching frozen coefficients vs recomputation using a consistent frozen orbital/density snapshot. Avoid changing the energy/action discretization or recomputing from a later state.
5. Report performance, memory and numerical equivalence across the tested configurations. Exercise a small experimental batch limit to demonstrate a bounded path even when hardware memory is ample. Do not intentionally trigger a device OOM or allocate an unsafe fraction of available VRAM.

Retain only justified optimizations; report which controls were useful and proposed future API needs. Finalize the user-facing memory interface after benchmarking, preferably at v0.3 release preparation. No arbitrary speedup threshold or mandatory full suite of speculative memory modes.

## 7. QuantumSystem solvers and electronic structure

### 7.1 Bound-state Schrödinger solver

Use as the first end-to-end GPU application after the PDE/operator infrastructure is ready. Implement the existing supported solver strategies and interfaces. Keep orbital fields, operator applications, residuals, mixing and norms on device. Small projected overlap/Hamiltonian matrices, Cholesky/eigenproblems and Ritz scalar/control work may be performed on CPU; transfer only the small objects and return projected rotations as needed. Preserve complex conjugation, the metric and all existing energy/shift/sign conventions.

Support existing initial states, including provided states and Gaussian/noninteracting initialization where applicable. Construction on CPU and one initial transfer is fine; iterative noninteracting solves should use the selected numerical backend. Preserve verbosity and convergence/failure diagnostics. Test analytic/reference bound states already used by the project, a noncubic grid, and a multi-state example; include a larger grid performance case where hardware permits. No extensive multidimensional Schrödinger research project; electronic structure is the focus.

### 7.2 Restricted HF

Port the current RHF machinery without changing physics. Use the existing density, Hartree and exchange projections and total-energy convention. The positive Coulomb operator C is normalized as in M3–5,

$$
\rho=2\sum_i|\psi_i|^2,\qquad
(K\psi_i)=\sum_j\psi_j C[\psi_j^*\psi_i].
$$

Do not add sign/occupation/4pi factors already present in HKQM. Use the GPU Poisson solver, pointwise and Galerkin products, and bounded scratch. If sharing pair calculations, validate symmetry including conjugation. Keep energy components, Ritz states, orbital residuals and convergence semantics unchanged. Test fixed-state energy/action and both existing solver strategies. Pure HF should not invoke Libxc.

### 7.3 DFT and global hybrids

Reuse the same HF/DFT orbital-residual and nested-SCF infrastructure, nuclear/isolated-system handling, initializations and convergence controls. Preserve M5 XC functional recipes, exact-exchange metadata, rejection of unsupported functional families, and energy terms. Pure semilocal must skip nonlocal exchange; global hybrids use the existing full-range Coulomb exchange with the metadata coefficient exactly once. Compare full energy decomposition against CPU at the same grid, quadrature and initial state; do not change SCF defaults to hide discrepancies.

All bulk orbital/density/potential arrays remain on GPU for native GPU calculations. Return GPU-resident state and operator data unless user requests transfer; scalar values, summaries and small metadata may reside on CPU. Use generic APIs wherever possible; user should not have to manually transfer arrays between solver stages.

## 8. GPU Libxc and Galerkin XC

### 8.1 Backends and library selection

Generalize the current CPU-specific `Vector` and `collect` based XC path while preserving semantics. Retain the existing default CPU Libxc.jl/JLL path and support an explicitly selected compatible CPU library build. Support native device evaluation with a correctly built HIP or CUDA Libxc library.

The maintainer's local target is Libxc 7.2.2, with separate CPU and HIP builds under /opt (e.g. /opt/libxc/7.2.2-cpu and /opt/libxc/7.2.2-hip; confirm actual install location). ROCm container/runtime version and device architecture will be those actually configured in the development environment. Do not assume a particular version/hardware capability. NVIDIA native path should use compatible CUDA Libxc. Do not make a local library installation or GPU library mandatory for CPU tests.

- Inspect the installed Libxc.jl version, actual linked Libxc library and upstream C headers/API for the chosen version. Reuse existing wrapper where sufficient; a small common C-interface adapter or an upstream Julia wrapper improvement is appropriate if needed. Avoid separate HIP/CUDA implementations. No direct CUDA.jl/AMDGPU.jl calls or extension modules within HKQM.
- Select library configuration explicitly using actual supported mechanisms. Keep metadata, handle initialization, capability checks and evaluation consistent with the very same library binary. Do not accidentally resolve version/flags from the JLL and evaluate against another ABI, or allow ambiguous symbol resolution with two builds in one process. Separate Julia processes/test configurations are acceptable for different builds.
- For device Libxc, verify version-specific on-device initialization flags, supported functions and derivative capabilities, buffer ownership and actual pointer conventions from headers/wrapper. Use portable host calls with valid device pointers obtained through supported generic array interfaces and appropriate GC lifetime protection. Libxc calls are host dispatches that launch device work, not calls from inside KernelAbstractions device kernels. Do not assume device pointer conversion or managed memory is interchangeable with host pointer access.
- Ensure selected library, array device and runtime context match. Establish ordering/visibility between generic Julia/KernelAbstractions operations and Libxc using a correct documented interoperable synchronization mechanism; a conservative synchronization boundary is acceptable before optimization. Test repeated dependent operations and multiple batches so asynchronous misuse is detected. Do not insert vendor-specific workarounds in HKQM; if generic interoperability is missing, document the blocker and needed common wrapper/API support. Never pretend a CPU copy is native GPU evaluation.
- Reuse functional handles and workspaces, manage lifetimes/cleanup reliably and safely across calls; preserve existing threading/locking semantics and avoid mutating global device flags unexpectedly. Explicitly validate device/library mismatch or unavailable derivative orders and missing fields; raise informative errors.

Provide an explicitly selected alternative where density/sigma batches move to CPU Libxc and results transfer back to the device for energy/operator assembly. This is a useful compatibility mode; document transfer cost and actual selected mode. Default/native device requests must not silently fall back. The two paths are tested separately.

### 8.2 Precision and derivatives

Preserve M5 behavior:

- Libxc FP64 internally for all supported caller types. FP32 density/sigma conversion, Libxc outputs and reconstruction of surrounding FP32 fields occur on GPU in native mode. No whole-calculation FP64 coercion. Complex physical states generate real density and gradient invariants; do not send complex values to Libxc.
- Preserve shapes, units, functional recipe/component combination, Libxc threshold behavior, metadata and component-level derivative capability checks. Do not conflate zk (energy per electron) with f=rho*zk (energy density); derivative fields correspond to f.
- Support requested derivative orders zero through three where the actual library/functional supports them, including all requested derivative fields from each GGA component. LDA sigma derivatives are mathematical zero; unavailable GGA derivatives are not. Ordinary SCF needs energy and first derivatives only; don't allocate high derivatives unconditionally.
- Check valid finite nonnegative physical density/sigma without scalar indexing or large hidden host copies. Scalar diagnostic reductions are acceptable.
- Preserve M5's derivative order budget and CPU nested ForwardDiff behavior; see Section 9 for first-order GPU AD.

### 8.3 Batched weak Galerkin XC

Current M5 code works cell by cell with local interpolation buffers and per-cell Libxc evaluation. Rework execution to allow multiple cells in a batch, evaluating the contiguous array of quadrature samples together on the selected device. Handle differing cell sizes/rules using grouped shapes, packed offsets or another measured compatible layout; don't assume all elements uniform. Keep memory bounded through experimental element batch sizing.

Preserve atomic-unit density and gradient evaluation at the same quadrature points:

$$
\rho=2\sum_i|\psi_i|^2,\quad
\nabla\rho=4\operatorname{Re}\sum_i\psi_i^*\nabla\psi_i,\quad
\sigma=\nabla\rho\cdot\nabla\rho.
$$

The M5 discrete energy and weak operator must remain mutually consistent. With interpolation B, physical derivative D_d, weights w, and g_d=2 f_sigma partial_d rho, the schematic weak operator is

$$
W=B^\dagger\operatorname{diag}(wf_\rho)B+
\sum_d\left[D_d^\dagger\operatorname{diag}(wg_d)B+B^\dagger\operatorname{diag}(wg_d)D_d\right].
$$

Use existing native-coordinate conversion and quadrature rules, correct shared-node assembly, and the active mass solve V=M^{-1}W; do not replace this with a strong-form GGA potential or change discrete projection. LDA omits gradients as appropriate. Reuse the shared tensor/workspace operations; specialize density/gradient combination, local launch batching and assembly where helpful. Cache or recompute frozen XC weights only consistently with the same frozen density. GPU `xc_density`, pointwise `evaluate_xc`, energy and frozen operator paths should be usable without an SCF solve. Avoid materializing all quadrature arrays when only the integrated value/action is needed.

Verify metric Hermiticity and the occupied fixed-state variational identity

$$
\delta E_{xc}=4\operatorname{Re}\sum_i\delta c_i^\dagger M V_{xc} c_i.
$$

Test shared Lobatto nodes, nonuniform/anisotropic grid, exact/lumped metrics, complex state phase invariance and consistent energy/operator response. Validate different batch sizes and CPU/native/staged Libxc with matched versions and functional variants.

## 9. Number types and first-order GPU AD

Support FP32, FP64 and corresponding complex types throughout the new device application pipeline. Preserve existing CPU types including BigFloat/high-precision construction and nested AD where previously supported. GPU BigFloat is not required. Explicitly test complex arithmetic, not just storage conversion; complex fields are essential for M7.

Implement first-order ForwardDiff propagation through GPU numerical operators and fixed-state energy/operator operations (including HF and XC). This is not a request for differentiating a converged self-consistent solution, geometry, basis construction or general eigensolver AD. Support the relevant real perturbations of complex orbital coefficients (complex-valued real/imaginary dual components) wherever fixed-state operators involve them.

Standard GPU BLAS does not accept dual-valued arrays. Use generic kernels for packing/unpacking or portable arithmetic where appropriate. For efficient large operations, consider separating primal and tangent components and applying the same BLAS primitives, including the product rule:

$$
y=Ax,\qquad \dot y=A\dot x+\dot A x.
$$

For constant operators, the second term is zero. For Helmholtz parameter derivatives it is not generally zero: propagate the derivative of kappa/energy-dependent weights or factors through the actual existing representation (use compatible analytical/AD construction where needed). Do not drop parameter derivatives by converting to a scalar merely to select a kernel/cache entry. Treat differentiated inputs and fixed grids/factors consistently. Reuse scratch for primal and partial channels; preserve ForwardDiff tags, values, partials and precision. Support at least representative multiple partial directions within one dual layer, or explicitly document a justified limitation and test it. Do not silently flatten perturbations or give zero tangents. Complex arithmetic follows the real-parameter chain rule.

At the Libxc boundary extract primal real FP64 arrays on device; evaluate one extra order of local partial derivatives and reconstruct dual values/partials on device. For example,

$$
\dot f=f_\rho\dot\rho+f_\sigma\dot\sigma,
\qquad
\dot f_\rho=f_{\rho\rho}\dot\rho+f_{\rho\sigma}\dot\sigma.
$$

Adapt the M5 neighboring-derivative scheme rather than rewriting the functional math. Retain derivative-order limit: requested order + dual depth <= 3, subject to all component capabilities; zk is primal under M5 conventions. First-order energy requires first derivatives; first-order frozen operator requires second derivatives. Explicit GPU order-three values where supported do not imply nested GPU AD. Test missing derivatives and error behavior. CPU staging, if explicitly chosen, may transfer primal density/sigma and needed derivative outputs, but native mode must reconstruct entirely on GPU.

Validate numerical operator directional derivatives (including Helmholtz parameter dependence), integration, complex density/gradient, XC energy and operator response, and relevant fixed-state HF/total-energy/operator paths against CPU ForwardDiff and independent finite differences at smooth, well-conditioned inputs. Include positive density away from Libxc cutoff transitions and real perturbations of complex orbitals. Do not change low-density threshold policy to pass derivative tests.

Nested GPU AD is optional only if naturally supported and validated; preserve CPU nested behavior and report actual supported GPU depth. Reverse-mode, geometry derivatives, and full SCF response remain later tasks.

## 10. Tests and verification

### 10.1 Test selection

Normal `Pkg.test("HKQM")` remains CPU-only, including on machines without vendor array packages or device access. Add documented opt-in flags, for example:

```julia
Pkg.test("HKQM"; test_args=["--amdgpu"])
Pkg.test("HKQM"; test_args=["--cuda"])
```

Exact flags may follow existing test conventions. Provide reproducible setup instructions for installing optional testing dependencies in the proper test/development environment and selecting native/staged Libxc configurations; a separate opt-in GPU test project is acceptable if needed. Do not add a mandatory GPU runtime to ordinary dependencies/tests. Explicitly requested GPU tests must fail clearly when prerequisites are missing or hardware is not functional; do not silently mark CPU work as a GPU pass. Native GPU XC test requests fail if the required native build is missing; explicit staged-only test configs can be run separately. Allow ordinary default CPU tests to remain silent about absent optional GPU hardware. Run with scalar GPU indexing disabled in vendor test code where supported; verify device-residency assertions, native backend metadata and real GPU execution. Use GPU synchronization for correct timing and dependent-call checks.

Maintain AMD and NVIDIA test paths. AMD is the primary local development target (maintainer's RX 6800 XT); NVIDIA is an intended second backend (maintainer's RTX 4060). Both should use the same common implementation. Run all compatible tests on actual devices available, recording platform/runtime/Libxc. If a backend cannot be exercised in the Codex environment, provide instructions and pending test status; do not fabricate results or claim verified portability. A lack of hardware is not permission to weaken correctness tests.

### 10.2 Minimum test matrix

| Area | Verification |
|---|---|
| CPU regression | Full existing test suite including M1–5, legacy tests and CPU nested AD |
| Tensor transforms | Independent direct tiny tensor reference, anisotropic/rectangular factors; transposes/adjoints, real/complex, workspace reuse and aliasing policy |
| PDE kernels | Existing manufactured/reference Helmholtz/Poisson tests, CPU/GPU same discretization and precision; exact and lumped; complex sources |
| Mass/metric | Apply/inverse consistency, integration, orthogonality, norm, derivatives and correct physical scaling |
| Galerkin local actions | Shared endpoint/face/edge/corner assembly; nonuniform cells; metric Hermiticity; repeated race-free operation |
| Schrödinger | Known bound/reference systems, multi-state, supplied states/initializers as applicable, eigenvalues, residuals, metric orthogonality |
| HF | Fixed-state density, Hartree, exchange, energies and operator actions; complex phase and exchange consistency; small convergent SCF cases |
| Native Libxc | CPU vs actual native device using matched C library version/functional, LDA/GGA/hybrid, shapes and precision, derivatives 0–3 when available, unsupported order error |
| CPU staged Libxc | Explicit staging route, correct device outputs and comparison to native/CPU where available |
| XC weak action | M5 variational identity and metric Hermiticity, LDA/GGA/global hybrid semilocal part, both metrics, complex coefficients and different batch sizes |
| DFT | Small convergent isolated systems; LDA, PBE, KT2 where supported, PBE0 and B3LYP or relevant existing recipes, same grids and initial states; energy decomposition and residual |
| AD | First-order GPU tangent vs CPU AD and finite differences, complex perturbations, multiple partials and Helmholtz parameter derivative; derivative-budget errors |
| Memory/workspace | Repeated applications, bounded scratch, different tested batch sizes, estimates vs measurements, explicit impossible budget diagnostic if implemented |

Use FP64 and FP32 where meaningful, ComplexF64 and ComplexF32 for representative primitive and fixed-state/solver paths. Do not require the full Cartesian product of cases. Test exact and lumped independently; no hidden switch to lumped. For full solver comparisons use matched discretizations and stopping tolerances; compare energies, residuals, and orthonormality; compare subspaces/projectors or phase-aligned states when phases or degeneracy make raw coefficients ambiguous. Use dtype-, scale- and conditioning-aware tolerances, derived from existing CPU numerical tests and sensible roundoff/discretization error; document any differences. FP32 convergence tolerances may need precision-appropriate values, but do not change FP64 acceptance to hide errors. Report existing nonconvergence separately from GPU-specific failures; choose reproducibly converging small reference systems for pass/fail.

For memory and execution checks, verify allocations and transfers through available instrumentation rather than relying solely on return array types. Test native XC against a known CPU build at the same version where possible (e.g. 7.2.2 CPU vs 7.2.2 HIP); default CPU JLL may expose fewer derivatives. Capability-based skips of specific unsupported derivative orders must be explicit, not replacement by zeros; requested unsupported orders must error. No special new threshold handling.

## 11. Benchmarks and scientific reporting

Implement reproducible benchmark driver(s) consistent with existing M1–5 infrastructure. Include command lines, parameters, warm-up, GPU synchronization, repetitions, timing statistics, version/hardware metadata, and machine-readable raw results with units. Treat CPU analytical integral/BigFloat construction, transfer/cache setup, compilation and warmed application/SCF timings separately; record cold/setup cost as well. Peak memory should distinguish logical arrays from measured total/allocator-pool usage; if a measure is unavailable, state that rather than guessing.

Benchmarks of interest:

1. Separable tensor-axis and whole transformations versus grid dimensions and FP32/64; optionally compare TensorOperations.jl and relevant legacy handwritten routines using mathematically equivalent work and comparable scratch allocation. Include permutations/assembly cost where relevant.
2. Poisson/Helmholtz standalone accuracy and performance; several sizes, exact/lumped, real/complex representatives. Large grid fits on device: straightforward BLAS baseline. Smaller workload: experimental additional concurrency. Memory-limited batches/blocks: compare memory and time.
3. Mass, derivative and local Galerkin operators; probe assembly/data layout bottlenecks.
4. Schrödinger solver basic end-to-end benchmarks including a larger single/few-state grid if available. Do not turn this into separate physical research.
5. HF and DFT fixed-state operators, XC evaluation (native vs staged, component derivative order and batch size), one SCF iteration and full converging calculations. Use representative existing simple atoms/molecules and a larger practical grid/system if available. Use matched basis/precision/convergence criteria; report convergence and iteration counts with times.
6. Memory breakdown by grid shape/order, number of orbitals, number type, execution strategy. Evaluate only feasible cases; do not allocate excessive VRAM intentionally. Include a small forced batch case to demonstrate correctness.

Prefer primary electronic structure benchmarks. Measure on AMD/NVIDIA hardware actually available and CPU; record actual GPU model, driver/runtime, library versions, Julia, CPU, RAM, thread settings, precision, solver/metric, element structure, nodal dimensions, quadrature and cache/batch settings. Do not impose a required numerical speedup. Explain unfavorable results, small-system underutilization, FP64 hardware constraints, memory/launch/permutation issues and limitations. No unsupported comparisons between different grids/accuracy levels.

## 12. Deliverables and completion criteria

- New GPU-capable implementation integrated with the merged CPU numerical and QuantumSystem framework; no new mandatory vendor runtime dependency, imports, extension or vendor-specific API in the new HKQM code.
- Complete existing CPU tests preserved and relevant new tests. Opt-in GPU test scripts/configuration and actual test results (including pending hardware/library cases).
- Minimal documentation and examples for selecting the backend with the user's array package, setting up native Libxc vs explicitly staged mode, running tests/benchmarks, supported precision/AD and limitations. Use the actual implemented interfaces; do not advertise speculative MemoryPolicy or planning API.
- Reproducible M6 benchmark driver(s), raw results and a milestone report in the established repository structure. Include architecture/legacy reuse, implemented operators/solvers, source/precision/device residency verification, test summaries and exact unresolved issues. Include recommendations for future memory interface based on benchmarks.
- Preserve legacy implementation until planned removal after magnetic milestone. Avoid unrelated refactoring. Note any legacy GPU implementation behavior reused, modified or left untouched.
- Record any unavailable prerequisites or unsupported generic operations clearly. Distinguish implementation complete from tested hardware and functional coverage; do not report the milestone as fully validated on an untested device or claim native Libxc without executing the native path.

A successful M6 provides a numerically accurate, device-resident route through the new Helmholtz/Poisson and HF/DFT framework with native and explicit CPU-staged XC, preserving CPU behavior and preparing complex/first-order AD capabilities for M7. The main release goal is a usable v0.3 electronic-structure package after M7 magnetic calculations and M8 legacy removal/documentation. General PDE and multidimensional Schrödinger applications, more complex memory management, advanced AD and further scientific extensions can be pursued separately.
