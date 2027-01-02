# Milestone 9 results

The baseline was `b79cefd083dd3b18d9674cbfd75d1825b6562d59` (Milestone 8,
PR #138). The result files here describe work against that checkout.
No solver algorithms or release versions changed. The public manual now
covers Gaussian Green operators, Galerkin construction and integration,
molecular electronic structure and magnetic currents. The previous
instructions, reports, benchmark inputs and archived workflows are in
[development](../README.md).

The workflow produced bound RHF and B3LYP references, calculated charge
current response and verified binary export. The large-grid scientific
acceptance remains pending. Both 129³ references were attempted and 257³
grid construction and execution planning completed. Neither target has
a completed reference and response pair.

## Reproducing the ring study

From the package root, use the [example driver](../examples/magnetic-ring-m9.jl)
or the [benchmark launcher](../../benchmark/milestone9.sh). The launcher
uses GNU time for elapsed and maximum resident memory. The selected
runs and their raw scalar outputs are in [ring.csv](../../benchmark/milestone9-results/ring.csv).
The [129³ B3LYP SCF trace](../../benchmark/milestone9-results/b3lyp-129-scf.csv)
records all 41 completed evaluations before interruption.
Empty fields indicate no measurement. A failed response check labels
a diagnostic iterate, including its flux and moment.

```sh
# Small exact-mass reference and response comparison
export OPENBLAS_NUM_THREADS=2 HKQM_RING_THREADS=4
export HKQM_RING_POINTS=7 HKQM_RING_RESPONSE_SHIFT=-1.8 HKQM_RING_RESPONSE_DAMPING=.8
HKQM_RING_ITERATIONS=100 bash benchmark/milestone9.sh rhf 4 --vtk --components
HKQM_RING_ITERATIONS=90 bash benchmark/milestone9.sh b3lyp 4 --vtk --components
HKQM_RING_ITERATIONS=45 bash benchmark/milestone9.sh b3lyp 4

# Extend the box at the same element width and keep the physical cut fixed
HKQM_RING_BOX=18 HKQM_RING_FLUX_OUTER=6 HKQM_RING_FLUX_Z=6 \
  HKQM_RING_ITERATIONS=60 bash benchmark/milestone9.sh b3lyp 6

# Refine the polynomial degree in the original box
export HKQM_RING_POINTS=9 HKQM_RING_RESPONSE_SHIFT=-3 HKQM_RING_RESPONSE_DAMPING=.55
HKQM_RING_ITERATIONS=105 bash benchmark/milestone9.sh rhf 4 --vtk --components
HKQM_RING_ITERATIONS=105 bash benchmark/milestone9.sh b3lyp 4 --vtk --components

# Inspect the target grids, then opt in to an electronic run
export OPENBLAS_NUM_THREADS=4 HKQM_RING_THREADS=8
bash benchmark/milestone9.sh b3lyp 16 --plan
bash benchmark/milestone9.sh b3lyp 32 --plan
HKQM_RING_MAXITER=1 HKQM_RING_ITERATIONS=0 HKQM_RING_VERBOSITY=1 \
  bash benchmark/milestone9.sh rhf 16
HKQM_RING_MAXITER=1 HKQM_RING_ITERATIONS=0 HKQM_RING_VERBOSITY=1 \
  bash benchmark/milestone9.sh b3lyp 16
HKQM_RING_MAXITER=12 HKQM_RING_ITERATIONS=0 HKQM_RING_VERBOSITY=1 \
  bash benchmark/milestone9.sh rhf 16
bash benchmark/milestone9.sh rhf 16
bash benchmark/milestone9.sh b3lyp 16
# Use 32 in the last two commands to request the 257³ electronic refinement.
```

The six wells use the original M7 radius of 2.2 bohr, depth of 5 hartree
and exponents (0.65, 0.65, 0.85) bohr⁻². The six electrons occupy the three
spatial orbitals seeded by symmetric and first-harmonic combinations of
Gaussians of exponent 0.75 bohr⁻². The external potential decays to zero.
Both methods use a 12-bohr full side length unless listed otherwise.
The field derivative is along +z at zero field with the gauge origin at
the ring center. SCF used shift −4.5 hartree, damping 0.45 and residual
tolerance 2 × 10⁻⁷ hartree. For the export gate both response residuals
had to be at most 2 × 10⁻⁶ hartree per respective numerical scale. This is
a run criterion for the illustration, independent of spatial accuracy.

The calculation uses Float64 coordinates, kernels and reference
coefficients, a 256-bit baseline for constructing the kernel, exact mass,
and the default 124-point rule with leading tail at 8192 bohr⁻¹.
The segment bounds are 0, 0.125, 0.5, 2, 8, 32, 128, 512, 2048 and
8192 bohr⁻¹ with counts 20, 18, 18, 16, 12, 10, 10, 10 and 10
respectively. Local and XC quadrature used their exact-mass defaults.
The default molecular-orbital response is complex Float64 with one
ForwardDiff tangent lane per real coefficient.

Libxc selected `hyb_gga_xc_b3lyp`, the VWN-RPA B3LYP variant, with
exact-exchange coefficient 0.20 and derivatives of orders 0, 1 and 2.
First-order self-consistent GGA response uses the second derivatives.
The main checkout environment ran Libxc 7.0.0 through Libxc.jl 0.3.27.
The CairoMakie environment resolved Libxc 7.2.2 through Libxc.jl 0.3.28.
The 25³ B3LYP reference energies agree across those two environments
to the precision shown below. In the numerical comparison the two
environments are identified in the CSV.

The timed 129³ B3LYP attempt used `HKQM_RING_VERBOSITY=2` and a
900-second interrupt timeout. The response step was still set to
−4.5 hartree and 0.45 in that attempt, which ended during SCF.
The two 33³ fast-step trials used −1.8 hartree and 0.8 for 100 response
sweeps. The 25³ initial 60- and 120-sweep trials used −4.5 hartree and
0.45. The first 18-bohr response attempt at 90 sweeps was interrupted
before returning a response result and was repeated at 60 sweeps.

## Calculated results

All converged SCF references carry occupation (2,2,2) and had metric
orthogonality errors below 10⁻¹⁵ in the post-SCF overlap check.
Reported energies are electronic model energies in hartree. The flux
is the +y trace through y=0, x∈[0,6] and z∈[−6,6] bohr, in nA/T.
The zz magnetic moment derivative uses the atomic unit
`e² a₀² / mₑ`. Positive and negative flux values are signed
components of the same trace.

| 12-bohr case | SCF sweeps | Electronic energy | Occupied Ritz energies | SCF residual |
| --- | ---: | ---: | --- | ---: |
| RHF 25³ | 132 | −9.71174708 | −0.75777059, −0.53169371, −0.53106033 | 1.97e−7 |
| B3LYP 25³ | 156 | −9.99522137 | −0.55431300, −0.39497995, −0.39455613 | 1.93e−7 |
| RHF 33³ | 108 | −9.72401413 | −0.75913363, −0.53291980, −0.53288984 | 1.86e−7 |
| B3LYP 33³ | 109 | −10.00867158 | −0.55548411, −0.39617267, −0.39615566 | 1.92e−7 |

Raising the degree from 6 to 8 at 3-bohr element width lowered the RHF
and B3LYP energies by 0.01227 and 0.01345 hartree respectively. The
splitting of the upper occupied pair shrank from 6.33 × 10⁻⁴ to
2.99 × 10⁻⁵ hartree in RHF, and from 4.24 × 10⁻⁴ to 1.70 × 10⁻⁵
hartree in B3LYP. The 25³ grid captures the circulating topology but the
energy changes show it is still a pilot. The historical exact-mass 11³ RHF
run also showed dominant diatropic circulation with significant nodal
divergence. The subsequent 5³ driver check was unbound.
[Milestone 7](milestone7-results.md) · [Milestone 8](milestone8-results.md)

| 12-bohr response | Sweeps | Final primal | Final tangent | Net | Positive | Negative | ξzz | Divergence L² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RHF 25³ | 100 | 1.62e−14 | 2.60e−10 | −12.80309 | 0.04467 | −12.84776 | −7.10211 | 0.03904 |
| B3LYP 25³ | 90 | 1.38e−13 | 3.85e−9 | −12.70182 | 0.05635 | −12.75816 | −7.08373 | 0.04242 |
| RHF 33³ | 105 | 3.43e−12 | 1.09e−8 | −13.00298 | 0.01120 | −13.01418 | −7.09284 | 0.01281 |
| B3LYP 33³ | 105 | 9.43e−12 | 2.05e−8 | −12.91668 | 0.01127 | −12.92795 | −7.07235 | 0.01443 |

The initial tangent residuals on these two references were approximately
0.463 and 0.495, respectively. On the 25³ B3LYP pilot at the same
response shift and damping, the 45-sweep calculation gave −12.70184 nA/T
and a tangent residual of 1.67 × 10⁻⁶. Compared with 90 sweeps, the
net flux changed by 2.04 × 10⁻⁵ nA/T and the zz moment derivative by
8.74 × 10⁻⁹ atomic units. The library version also differed between those
two runs. Earlier response pilots with shift −4.5 and damping .45
failed the residual check at 60 RHF sweeps and 120 B3LYP sweeps.
Increasing the step via shift −1.8 and damping .8 improved the 25³
checks. The same choice on the 33³ grid destabilized both responses.
The final primal residuals were 0.384 (RHF) and 0.165 (B3LYP), with
tangent residuals of about 4.3 × 10⁵ and 4.0 × 10⁵ after 100 sweeps.
The export gate withheld both fields.

At 33³ the more conservative response shift −3 hartree and damping 0.55
met the residual check for both methods. Relative to 25³, RHF and B3LYP
net flux changed by −0.200 and −0.215 nA/T, and ξzz changed by +0.00927
and +0.01138 atomic units. The nodal divergence L² fell by about a factor
of three. The dominant midplane current circulates clockwise on both
grids. At the common shared node (3,0,0) bohr, the B3LYP y-component was
−0.08530 (25³) and −0.08227 (33³) atomic units, while RHF changed from
−0.08455 to −0.08112. This is a comparison at one physical node
shared by both grids. The VTK reader checks orientation independently.
The [published illustration](../../docs/src/assets/gaussian-ring-b3lyp.png)
uses the 33³ B3LYP data.

The 18-bohr box retained degree six and 3-bohr element width. Its
37³ B3LYP reference had energy −9.99520582 hartree, a +1.55 × 10⁻⁵
hartree change from the 12-bohr box. Largest occupied boundary
coefficient fell from 7.07 × 10⁻⁴ to 4.43 × 10⁻⁶ in native normalized
coefficient units. The central flux cut stayed fixed in physical
coordinates. The 60-sweep response had primal and tangent residuals
of 1.58 × 10⁻¹¹ and 2.20 × 10⁻⁷ hartree, with net flux −12.70178 nA/T
(+3.92 × 10⁻⁵ nA/T from the 12-bohr case). Positive and negative flux
were +0.05476 and −12.75653 nA/T. The moment derivative was −7.08351
atomic units and the divergence L² was 0.04244. The change in net flux
is comparable to the independent response-iteration check, so the two
runs do not resolve a box shift at that finer scale. The full-box moment
uses the larger integration domain. The divergence norms above have scale
`e² a₀⁻³ᐟ² / mₑ`. They are nodal continuity diagnostics and remain
nonzero even when the response residual is small. The component and
occupation-weighted orbital sums agreed to better than 8 × 10⁻¹⁶ in
the relative nodal checks.

A central finite-field comparison on the same 25³ RHF grid used
±0.0001 atomic units of field (±23.505 T). Both calculations converged
after 89 updates to a 1.92 × 10⁻⁹ hartree residual. The central derivative
was −12.80331 nA/T, within 0.00022 nA/T of the 100-sweep response at the
same face. Only one step size was tested. Run `julia --project --threads=4 benchmark/milestone9-finite-field.jl` to repeat it.
[Finite-field benchmark](../../benchmark/milestone9-finite-field.jl)

## CPU resources and target-grid limitations

Measurements used an AMD Ryzen 9 9950X, 16 cores and 32 hardware threads,
with 60.5 GiB visible RAM, Julia 1.13.6, ILP64 OpenBLAS and ForwardDiff 0.10.39 in the main environment. The CPU runs
used 4 or 8 Julia threads and 1, 2 or 4 BLAS threads as recorded in the
CSV. Timings include JIT compilation and reflect concurrent validation
jobs. The logged stage RSS is the **process high-water mark by the end
of the stage**. It is cumulative across stages and can include earlier
work or plotting-library initialization. GNU time reports the peak for
the whole process. In a separate end-to-end 25³ B3LYP repetition with
CairoMakie, Linux VmRSS sampled every 100 ms peaked at 1931 MiB during
grid construction, 1868 MiB during SCF, 1897 MiB during response, 1864 MiB
during VTK export and 1906 MiB during plotting. Those are sampled
stage-specific maxima. These RSS measures are distinct from Julia
allocation totals.

| Case | Grid s | SCF s | Response s | Analysis s | Export s | Plot s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25³ RHF | 13.8 | 23.3 | 114.4 | 7.0 | 4.2 | | 1389 |
| 25³ B3LYP with CairoMakie | 11.6 | 30.9 | 105.0 | 8.4 | 4.2 | 14.9 | 1891 |
| 33³ B3LYP fast-step trial | 14.5 | 51.5 | 316.2 | 7.1 | | | 1487 |
| 33³ RHF | 12.5 | 31.2 | 278.7 | 6.7 | 3.8 | | 1332 |
| 33³ B3LYP | 12.7 | 43.1 | 295.5 | 6.8 | 3.1 | | 1437 |
| 37³ B3LYP, 18-bohr box | 11.8 | 65.9 | 248.7 | 3.0 | | | 1450 |
| 129³ RHF one-update probe | 29.1 | 40.4 | | | | | 1729 |
| 129³ RHF 12-update probe | 23.8 | 175.1 | | | | | 1744 |
| 129³ B3LYP one-update probe | 28.0 | 52.8 | | | | | 2169 |
| 129³ B3LYP 900-second attempt | 27.2 | time limit | | | | | 2246 |
| 257³ B3LYP grid plan | 99.1 | | | | | | 1897 |

The 129³ one-update probes included two Fock or Kohn–Sham evaluations,
plus approximately 2.8 seconds of model and seed construction before SCF.
They returned bound, unconverged occupied energies, with final residuals
of 0.727 hartree (RHF) and 0.745 hartree (B3LYP). The 12-update RHF
probe gave −9.71914762 hartree with residual 0.08189 hartree and all
occupied Ritz energies negative. The full-budget 129³
runs were started separately. The B3LYP run reported 40 updates before
the 900-second timeout, reaching −10.00911822 hartree and a residual of
0.001304 hartree. The interruption sampled a generic CPU contraction
in element-local product projection inside the occupied Fock action.
The stack sample identifies the interrupted operation. The full RHF process
terminated without a final SCF record. The measured SCF costs and moderate-grid dual response timings exceeded
the validation run budget for a complete 129³ workflow.

At 129³ the logical B3LYP estimator reported 1121 MiB for real SCF and
1817 MiB for complex SCF. At 257³ it reported 8533 and 14038 MiB.
These are **estimates**. The complex figures are only a lower planning
proxy for first-order magnetic response, which adds tangent fields and
additional scratch. One complex dual field alone occupies 65.5 MiB at
129³ and 518 MiB at 257³. No electronic run was launched at 257³ once
the smaller target did not complete and the refinement's execution
and memory demands were established. Neither the M6 benchmark nor this
grid-build test certifies full six-electron SCF or response practicality.

## Validation

- The default CPU suite passed 1,343 assertions on the clean baseline
  and in the working checkout with the relocated support files.
  `OPENBLAS_NUM_THREADS=1 julia --project --threads=4 test/runtests.jl`.
  The affected magnetic tests passed all 140 assertions after the moves.
  `julia --project --threads=4 test/test-milestone7.jl`.
- `julia --project examples/poisson-helmholtz.jl` reported max errors
  0.003079 bohr⁻¹ and 0.02037 for the positive Coulomb and screened
  Gaussian tests on 25³ nodes. For H₂, `julia --project examples/electronic-structure.jl`
  converged RHF and B3LYP to −1.13176123 and −1.17865494 hartree total,
  respectively. The B3LYP density integrated to 2.000000000000006.
  The executable CPU snippets in the two introductory tutorials were
  evaluated, including application of the frozen KS operator.
- `julia --project development/examples/magnetic-ring-m9.jl --smoke` produced a 15³
  B3LYP setup check with status `:maxiter` after five sweeps (residual
  0.289 hartree). It skipped response as intended.
- CairoMakie 0.15.13 passed all 20 optional plotting checks in
  `test/test-milestone8-makie.jl`. The published plot uses the calculated
  B3LYP current and the independent binary reader checked the real RHF
  and B3LYP VTK exports and the analytic visualization fixture.
  It verified field finiteness, nonuniform coordinates, component order,
  charge-current direction on the midplane and physical scales. Python VTK
  and a ParaView GUI were unavailable.
- No GPU device was accessible and no native device Libxc library was
  configured. Staged and native GPU executions remain untested
  in this milestone. No GPU timings are inferred from the CPU checks.
- Documenter 1.20.0 built the manual in an instantiated environment with
  the checkout developed locally. Navigation, local links, image paths,
  and generated math markup were checked. Deployment was skipped for
  the local build.
