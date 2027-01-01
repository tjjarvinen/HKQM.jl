# Milestone 6 results

The GPU numerical path starts from the Milestone 5 discretization and the
KernelAbstractions compatibility update on `GPU_support`. The two submodules
continue to share the separable contractions, mass and Green operators.
Kernel construction uses the same scoped CPU BigFloat arithmetic. A completed
host grid can be uploaded separately to time and reuse those factors.
Helmholtz shifts update the scalar auxiliary weights on every application.

Global contractions use the legacy handwritten reshape, permutation and
matrix-multiplication layout where the arrays and scalar type support
device BLAS. The device Green workspace uses packed y-axis input and output
buffers. Strided element views, mixed coefficient types, and ForwardDiff
coefficients can use portable coefficient kernels. An experimental Green
workspace can hold homogeneous complex factors for repeated applications.
Exact mass factors are one-dimensional Cholesky factors. Device projection
uses independent triangular solves for each tensor column. Element load
assembly uses ordered per-cell updates so that overlapping nodes sum
without atomics. The legacy solver has no role in this path.

The existing eigensolver and restricted HF/DFT loops own resident arrays,
with projected matrix control and Ritz diagonalization on the host. Hartree
and exchange reuse bounded full-field scratch, and occupied pair symmetry
retains complex conjugation. The XC scratch packs different cell shapes
into contiguous batches. Frozen weak XC coefficients follow the density
snapshot used for the energy. The external Libxc adapter requires a
version- and mode-compatible shared library, and the staging mode is
explicit.

## CPU measurements

Raw synchronized samples are in `benchmark/milestone6-results`.
The local runs used Julia 1.13.5, KernelAbstractions 0.9.48, Libxc.jl 0.3.27
and CPU Libxc 7.0.0, a Ryzen 9 9950X with 2 Julia threads and 1 OpenBLAS
thread. The two grids use 32 auxiliary points, a Gaussian well, and
different orders and metrics. The times are within-configuration
measurements, with five warmed repetitions in addition to the cold call.

| Operation | Exact FP64, 7³, ms | Lumped FP32, 13³, ms |
| --- | ---: | ---: |
| Poisson load with reused scratch | 0.020 | 0.058 |
| Helmholtz real load with reused scratch | 0.021 | 0.057 |
| Helmholtz complex load with reused scratch | 0.085 | 0.520 |
| Fixed-state HF energy | 0.326 | 0.265 |
| PBE0 XC energy, batch 1 | 0.197 | 1.485 |
| PBE0 XC energy, batch 4 | 0.141 | 0.998 |
| PBE0 XC energy, batch 16 | 0.135 | 1.198 |
| Full Schrödinger solve | 2.843 | 17.655 |
| Full RHF solve | 6.682 | 32.535 |
| Full PBE0 solve | 12.658 | 265.404 |

All six recorded CPU solves converged. The exact case took 21, 22 and 23
iterations for the three solvers, and the lumped case took 157, 145 and
137. The Poisson analytical relative L² errors were 0.208 and 0.00945,
respectively. These coarse solver-throughput cases have different
discretization accuracy. CPU XC improved from batch 1 to batch 4 on both
grids. Batch 16 gave a further improvement for 7³ and took longer for
13³. Energies across batches agreed within the respective precision.

## AMD measurements

The RX 6800 XT runs used Julia 1.13.5, KernelAbstractions 0.10.9,
AMDGPU 2.13.1 and the local ROCm 10.2 installation. HIP reports version
7.17.26434. The installed AMDGPU release hit a Julia generated-function
world-age error in a standalone GPU broadcast. Validation used a
temporary copy with the `KernelState` definition moved ahead of inclusion
of `runtime/Runtime.jl`, and compiled-module caches disabled. This change
is confined to the test environment.

On the exact FP64 7³ grid, device Poisson took 0.683 ms with reused
scratch, fixed HF took 6.00 ms and the full staged PBE0 solve took
218.5 ms. The latter converged in 23 iterations as on the CPU grid.
This workload is small enough that launch and synchronization costs
dominate. For staged PBE0, larger XC batches reduced semilocal energy
time from 3.38 ms at batch 1 to 1.84 ms at batch 4 and 1.51 ms at
batch 16. The three batch energies agreed with the CPU result.

The single-transform layout comparison on the same small device grid
measured 40.4 μs packed and 30.9 μs direct, using 10,976 and 5,488
bytes of contraction scratch. With 32 auxiliary terms, mixed complex
Helmholtz took 0.600 ms and homogeneous cached complex factors took
0.880 ms. The cached mode used 21,952 bytes of contraction scratch
plus up to 75,264 bytes of converted factors. Two independent
Helmholtz images took 1.33 ms sequentially and 2.13 ms with two tasks.
The experiment reproduced the same numerical results in each mode.
A production solver continues to use sequential quadrature and orbital
work. The CPU construction of the warmed 7³ grid took 71 ms in this
run. The first upload included device compilation and took 9.33 s.

Native HIP PBE0 on 7³ took 266.3 ms for the full solve, also in 23
iterations. Per-batch synchronization was visible at this scale. The
semilocal energy time fell from 4.18 ms at batch 1 to 1.64 ms at
batch 16. For staged FP32 on the lumped 13³ grid, batches 1, 4 and 16
took 11.35, 6.01 and 4.67 ms for the semilocal energy, respectively.
The matched CPU and GPU Poisson errors were both approximately 0.00945.
The 13³ direct y layout took 29 μs and the packed layout took 87 μs
for a single transform. The two-task pilot took 2.62 ms versus 1.31 ms
sequentially. Further throughput and memory conclusions need larger
or multiple occupied blocks.

| Benchmark process | HIP used pool high-water, bytes | HIP reserved pool high-water, bytes |
| --- | ---: | ---: |
| 7³ exact FP64, staged XC | 28,281,782 | 28,281,782 |
| 7³ exact FP64, native XC | 28,132,534 | 28,132,534 |
| 13³ lumped FP32, staged XC | 48,287,263 | 48,287,263 |

The logical estimate with headroom was about 42.2 MB for the FP64
batch-4 case and 42.7 MB for the FP32 batch-4 case. It includes two
full local-workspace allowances. Pool counters accumulate over the
benchmark process and cover pooled allocations. Julia host allocation
counters, pooled device bytes, pooled reserved bytes, and total driver
memory have different scopes. Device-wide peak memory was unavailable.

A configurable XC batch size is useful for differing quadrature shapes
and transfer costs. The small-grid results favor sequential scheduling
and do not justify enabling extra tasks or a converted-factor cache by
default. The packed GEMM layout is available for heavier contractions.
A public memory policy should wait for larger-grid profiling.

## 128³ and 256³ scaling

The large cases use an eight-bohr cube, the same Gaussian well, lumped
mass, and a 32-point Green quadrature. Each axis uses 16 or 32 Lobatto
elements, respectively. All elements have nine local nodes except the
last, which has eight so that sharing element endpoints produces exactly
128 or 256 distinct nodes. Each size builds its factors once on the CPU
and reuses them on the GPU. Timings use eight Julia threads and eight
OpenBLAS threads with matched FP64 coefficients and Libxc 7.2.2. GPU
XC uses the native HIP build with a batch size of 128 cells.

The FP32 128³ pilot completed the CPU Green and local operator timings,
then failed the HF occupied-state orthonormality check. On the same
normalized seed, the weighted reduction returned 1.0, the FP32 BLAS dot
used by the check returned 0.9999701, and an FP64 accumulation returned
1.000000016. The FP32 validation tolerance was 1.526e-5. The large paired
runs therefore use FP64 throughout.

| Operation | 128³ CPU, s | 128³ GPU, s | 256³ CPU, s | 256³ GPU, s |
| --- | ---: | ---: | ---: | ---: |
| Poisson load, reused workspace | 0.1418 | 0.0487 | 1.483 | 0.71 |
| Helmholtz load, reused workspace | 0.1494 | 0.04869 | 1.483 | 0.7103 |
| Y derivative | 0.007585 | 0.0007429 | 0.0719 | 0.008879 |
| Local potential application | 0.008839 | 6.391e-05 | 0.0706 | 0.0009518 |
| Fixed-state HF energy | 0.3745 | 0.1134 | 4.162 | 1.578 |
| Semilocal PBE0 XC energy | 1.306 | 0.5571 | 9.705 | 4.5 |
| RHF, one SCF update | 0.822 | 0.2714 | 9.51 | 3.791 |
| PBE0, one SCF update | 5.627 | 3.599 | 46.57 | 45.56 |

Entries are seconds per application. Operator rows use the median of
three warmed calls. Electronic rows use one warmed call. The SCF rows
time one update and its energy and residual evaluations. At 256³ the
native GPU PBE0 update took 28.5 s on the cold call and 45.6 s on the
single warmed call, so the warmed CPU and GPU timings are too close
to infer a stable speedup from this run. The GPU Poisson
load was 2.91× faster at 128³ and 2.09× faster
at 256³ for this CPU and GPU configuration.

Across both sizes, the largest CPU/GPU relative L² difference for the
complete Poisson and Helmholtz loads was `2.44e-16`.
The largest absolute difference across the HF energy, PBE0 XC energy
and the two one-update energies was `1.78e-15 Eₕ`.

CPU factor construction took 27.4 s and 45.2 s.
The respective first device uploads took 7.63 s and
7.60 s, including compilation triggered by the upload.
A single separable GPU transform took 1.53 ms packed and
1.80 ms direct at 128³, and 22.33 ms packed and
28.72 ms direct at 256³. HIP used-pool high-water marks
were 5.31 GiB and 9.72 GiB for the two recorded runs.
The sampled local potential needs a full coefficient field on the
GPU. Its benchmark budget was 16 MiB at 128³ and 128 MiB at 256³.
The local-potential timing includes evaluation of the callable on the
CPU. The GPU row times multiplication with the sampled field already
resident and excludes sampling and upload.

Raw results are in
`benchmark/milestone6-results/rx6800xt-cpu-128-fp64-lumped.toml` and
`benchmark/milestone6-results/rx6800xt-cpu-256-fp64-lumped.toml`.

## Validation status

The clean starting checkout passed 1,044 default CPU assertions, and the
updated default suite passed 1,055. The additional CPU assertions cover an
independent rectangular complex contraction, Green workspace reuse and
aliasing, bounded XC batch equivalence and two simultaneous HF derivative
directions against finite differences. The separately invoked legacy
`test/tests.jl` passed 159 assertions with one existing broken test. The
disabled legacy tensor and nuclear-potential scripts stopped at the same
errors on the clean checkout and on this implementation. The former
converts a ForwardDiff dual to `Float64` in the old integrator. The latter
calls `Array` on a legacy `PotentialTensor`.

The RX 6800 XT passed 271 GPU assertions with explicit staging and 271
with native HIP Libxc, with scalar indexing disabled. These runs
exercised real and complex coefficients, FP32 and FP64, exact and lumped
metrics, screened parameter and fixed-state energy derivatives, and
pointwise and weak XC. The solver comparisons covered a two-state
Schrödinger solve, both RHF strategies, and LDA, PBE and PBE0 SCF. The
NVIDIA runtime was unavailable on this host. The `--cuda` route remains
pending hardware validation.

The native HIP isolated-helium example converged in 64 sweeps at
`−2.894806648172583 Eₕ` on a 25³ exact grid with the Gygi `a=2` potential,
five Lobatto nodes per element axis, and eight-point local and XC
quadrature. The CPU run used the same grid, seed, tolerances and Libxc
7.2.2 host build. It also took 64 sweeps and gave
`−2.894806648172608 Eₕ`, within `2.5e-14 Eₕ` of the GPU energy.

The on-disk Libxc 7.2.2 host build lives in a directory labeled
`7.2.1-cpu`. The matching HIP path is
`/opt/libxc/7.2.2-hip/lib/libxc.so`. Native and staged pointwise tests
covered LDA, PBE, KT2, PBE0 and B3LYP. The tested builds reported
derivative orders zero, one and two for those recipes. The tests
explicitly verified that requesting order three raised an error.
Libxc.jl emits its own default HIP configuration advisory on AMDGPU
load. HKQM native evaluations used the explicitly configured HIP
binary and reported `:native` in the functional metadata.

See [GPU electronic structure](../manual/gpu-electronic-structure.md) for reproduction
commands. The opt-in benchmark includes a packed/direct y-layout comparison
and a cached/mixed complex Helmholtz comparison. Device-wide memory profiling and full large-grid SCF convergence remain pending.
