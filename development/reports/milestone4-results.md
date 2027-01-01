# Milestone 4 isolated electronic structure results

## Reproduction

The development branch starts at merged Milestone 3 commit
`b63d172baf5fa45bb8db6548bbf3aea3bf7c71dd`. The primary calculations ran
against `0bc2578d38ed8177f585fb44e99d613fc93ab35c`. The matched damped
refinements ran against `583c4341f63508df89d59b44991fbe0cbdff6915`, which
also preserves caller-selected energy units in composed local potentials.
The targeted additional shell calculations ran against `66ba67b`, after
adding safeguarded Newton steps to Gygi normalization.
The records carry the input geometry, numerical setup, resolved
regularization coefficients, solver diagnostics and data-producing revision
for each row. Both studies used Linux x86-64 on an AMD Ryzen 9 9950X with
Julia 1.13.5, two Julia threads and one BLAS thread. Direct dependencies included
AtomsBase 0.5.3, Unitful 1.29.0, PolynomialBases 0.4.28, QuadGK 2.11.3
and SpecialFunctions 2.9.2. Timings are wall clock
with first-use compilation included. The runs shared the host with other
verification jobs.

```sh
julia --project -t2 test/runtests.jl
julia --project -t2 examples/isolated-electronic-structure.jl
julia --project -t2 benchmark/milestone4.jl potentials
julia --project -t2 benchmark/milestone4.jl extended /tmp/m4-runs.toml
julia --project -t2 benchmark/milestone4.jl refinement /tmp/m4-runs.toml
julia --project -t2 benchmark/milestone4.jl additional /tmp/m4-runs.toml
python benchmark/milestone4-summary.py
```

The dataset and field definitions are in `benchmark/milestone4-results`.
The reproduction README in that directory gives the Psi4 environment,
the basis sequence, the radial solver, the plotting command, the quick
preset and case selection. The complete comparison CSV and threshold CSV
carry run IDs for resolving candidate configurations to exact axes and
quadrature settings.

## Radial validation

Independent FP64 quadrature gave Harrison's three dimensionless moments
as approximately `−3.0e−18`, `−6.5e−19` and `−4.8e−18`. Gygi's signed
coefficients for `a = 1, 2, 4, 6, 8` were −0.3644229386003,
−0.1965341894148, −0.1020055863243, −0.0688425627335 and −0.0519470284097.
The independent norm errors were at most `2.3e−16` and the differential
equation errors at the sampled radii were at most `7.2e−15` hartree in FP64.
The sampled own-center gradients were zero. The Gaussian integrated charge
error was `−2.2e−16`. Tests exercise the center Hessians, far-field sign,
Gygi Z scaling, physical length conversions, FP32 paths and BigFloat
radial evaluation. See `potential-checks.toml` for the FP32 observations.

The modern grid/system Harrison approximation with the old sign, width
rule and distance offset was removed. The legacy grid/position/symbol
entry point now uses the same attractive radial kernel as the modern
operator. Explicit widths reproduce model parameters independently of the
historical empirical conversion. See the [API and migration guide](../manual/isolated-systems.md).

## Independent references

Psi4 1.11 converged all 30 conventional point-Coulomb calculations, using
cc-pVTZ, cc-pVQZ and cc-pV5Z on each of ten fixed geometries. Selected
total energies and last-basis changes are below. The reference scripts
also save kinetic, attraction, Hartree and exchange terms, spatial samples
and occupied energies. The final differences are an observed basis
sensitivity.

| System | cc-pV5Z total (hartree) | V5Z minus QZ (hartree) |
| --- | ---: | ---: |
| He | −2.861624835 | −0.000110607 |
| H₂ | −1.133608187 | −0.000149153 |
| Be | −14.573012039 | −0.000043912 |
| Ne | −128.546770130 | −0.003300470 |
| H₂O | −76.067090832 | −0.002255493 |

The HelFEM tables give independent smooth-minus-point differences for
Gygi He, Be and Ne. At `a=2` the He point total is −2.8616800 hartree
and the smooth total is −2.8622990 hartree. The Be and Ne smooth totals
at `a=2` are −14.5749916 and −128.5475358 hartree. The supporting tables
round the orbital energies to four decimal places, and give differences
in the radial density maxima. Lehtola observed that orbital energies
and shapes respond more weakly than total energies to changes in `a`,
and that cancellations can make total-energy errors nonmonotone.
[Lehtola paper](https://doi.org/10.1021/acs.jctc.3c00530) and
[HelFEM supporting tables S1–S2, S9–S10 and S17–S18](https://doi.org/10.1021/acs.jctc.3c00530.s001).

Independent radial finite differences separate Harrison and Gaussian
discretization from regularization for H. The driver uses three spacings
and two outer radii and estimates the leading spacing error by Richardson
extrapolation. At `c=0.4` bohr the Gaussian reference is −0.433214912
hartree, a +0.066785088-hartree model difference from point H. For Gygi
H and He⁺, the independent smooth and point energies are identical
(`−Z²/2`), while the analytic orbitals differ in the core. The report uses
the corresponding analytic references for energy and shape separately.

Solala et al. used the point-Coulomb Hamiltonian with a bubbles-and-cube
representation at the same H₂ bond length. Their Table I reports
−1.133629272 hartree at 0.05-bohr cube spacing and Section VII
extrapolates to −1.133629609 hartree. Those historical values provide
a point comparison for the Harrison width experiments. Their water
input was reported at an O–H length of 1.80885 bohr, whereas the present Psi4 comparison uses the full shared Cartesian
coordinates in `systems.toml`.
[Solala et al., Table I and Section VII](https://doi.org/10.1063/1.4976557).

## Electronic structure outcomes

The study recorded 113 attempted runs. Of those, 82 met their configured
criteria, 30 reached the iteration cap and one stopped at a time budget.
H, He⁺, He, Li⁺, Be, H₂⁺, H₂ and HeH⁺ each had a converged calculation.
The representative H and He/H₂ results below and in the convergence
tables use exact mass unless the entry is explicitly lumped.

| Additional case | Electronic energy (hartree) | Point nuclear repulsion (hartree) | Total (hartree) | Residual (hartree) |
| --- | ---: | ---: | ---: | ---: |
| Li⁺, Gygi, damped | −7.237200521 | 0 | −7.237200521 | 1.83e−5 |
| Be, Gygi, refined p | −14.574997439 | 0 | −14.574997439 | 1.94e−5 |
| H₂⁺, Gygi | −1.284096355 | 0.714285714 | −0.569810641 | 1.37e−5 |
| HeH⁺, Gygi | −4.299501032 | 1.369863014 | −2.929638019 | 1.98e−5 |
| Ne, Gygi, refined and damped | −128.537282600 | 0 | −128.537282600 | 1.13e−4, iteration cap |
| H₂O, Gygi | −84.999038738 | 9.194964854 | −75.804073883 | 6.64e−3, iteration cap |

The initial Li⁺ update stalled, and a more compact grid with damping 0.24
converged. Be resolved the two radial s shells and the higher-p result
agreed closely with the same-model HelFEM reference. Ne started with
two s functions and the entire three-component p block. Reducing
damping lowered its residual substantially, but both damped Ne runs
remained above the `2e−5` target. The refined residual still leaves the
−128.537282600-hartree result diagnostic. Its difference from the matched
HelFEM total is about +0.01025 hartree. The sharper Ne attempt stopped
after more than 330 seconds without a completed result. Its 13-point
local rule exceeded the 16 MiB workspace budget for reusable static
samples. The water jobs retained millihartree-scale residuals; the
fine-core resolution and occupied-subspace optimization remain open
for that geometry. These unconverged results are excluded from the
independent accuracy thresholds.

## Resolution and stability

The table holds each smooth model fixed. It uses exact mass, a fixed
eight-point Gauss–Legendre local rule, and damping of 0.24. At each species
and family the first three columns vary element sizes with degree four.
The final column raises the polynomial degree to six on the middle
grid. The unique DOFs per orbital are 9,261, 15,625, 35,937 and 50,653,
respectively. The full axis definitions and the separate degree-three
trials are in the records.

| System and model | Coarse h | Middle h | Fine h | Middle h, higher p |
| --- | ---: | ---: | ---: | ---: |
| H Gygi, `a=2` | −0.49681414 | −0.49996808 | −0.49998750 | −0.50000499 |
| H Harrison, `c=0.4` | −0.47435105 | −0.49970320 | −0.50003480 | −0.50003069 |
| H Gaussian, `c=0.4` | −0.43292506 | −0.43321597 | −0.43322135 | −0.43323339 |
| He Gygi, `a=2` | −2.84469608 | −2.86184526 | −2.86194816 | −2.86229781 |
| He Harrison, `c=0.2` | −2.71707288 | −2.85964054 | −2.86151882 | −2.86174243 |
| He Gaussian, `c=0.2` | −2.48034307 | −2.48187151 | −2.48189899 | −2.48217159 |

Several fine h and high p cases stalled with damping of 0.7, sometimes with
positive Ritz energies and very large differential residuals. The matched
0.24 studies converged to `2e−5` hartree. The large residuals flag iteration
failure even where a Ritz energy looks plausible. The existing solver and
negative preconditioner shifts were retained.

Raising the H half-box from 5 to 8 to 12 bohr with the inner elements fixed
changed the Gygi `a=2` energy from −0.501427795 to −0.499968077 to
−0.499962390 hartree. Once the outer-layer fraction is modest, the last box
extension probes a much smaller error than the first one; the smooth energy
error does not decrease monotonically. Compare boundary-layer fractions
with the stored layer faces, since the layer thickness varies with the outer
elements.

For narrow H Harrison `c=0.12`, raising local quadrature from 8 to 18 on
the same middle grid moved the energy by about `−5.08e−4` hartree. A
remaining discrepancy with the independent radial energy and the sensitivity
to h and p show the interplay of orbital resolution and local quadrature.
For broader Harrison `c=0.4`, shifting H off the central interface by
`(0.16, −0.19, 0.13)` bohr changed the energy by `−3.24e−5` hartree.
Shifting both the box and nucleus together changed it by approximately
`2e−15` hartree. The measured relative placement difference exceeds several
of the aspirational energy levels.

At fixed H box and basis, doubling the auxiliary quadrature counts and
tightening the eigensolver tolerance had a much smaller effect than refining
the nuclear basis or changing placement. Across smoothing strengths the
finite-width errors and basis requirements differed markedly. For H, the
independent Gaussian reference moves from −0.433214912 at `c=0.4` to
−0.462607382 at `c=0.26` and −0.489091277 hartree at `c=0.12`.
The corresponding Harrison reference moves much less with width. For
Gygi H the continuum energy stays fixed as `a` increases, so the changes
in computed energy across the `a` sequence quantify numerical sensitivity
to the sharpened model. The two sharpest H cases required the smaller
damping in the tested fine h setup.

## Orbital and density diagnostics

The benchmark reconstructs densities and gradients on common Cartesian
points using the element derivative matrix and interpolation. It stores
core and valence comparisons, occupied energies, normalization, orbital
overlaps for analytic one-electron references, and a coarse radial peak
estimator for atomic shells. The Ne 2p samples use the combined occupation
of the p block where the orbital set is converged. The point-Coulomb and
Gygi orbitals have different core gradients even in the continuum, since
the latter removes the cusp. These diagnostics characterize the occupied
orbitals and density for future magnetic-current work.

The signed deviation, shape and cost tables below use only the completed
measurements and distinguish independent same-Hamiltonian references, point
references and same-model grid changes.

| Case | Smooth total error (hartree) | Point total error (hartree) | Example spatial comparison |
| --- | ---: | ---: | --- |
| H Gygi, middle grid | +3.19e−5 | +3.19e−5 | Smooth orbital overlap deficit 1.75e−6, sampled valence gradient error 0.54% |
| H Gygi, expanded high-order grid | +2.99e−8 | +2.99e−8 | Smooth orbital overlap deficit 8.23e−10, smooth valence gradient error 0.016% |
| He⁺ Gygi, `a=1` | +3.62e−4 | +3.62e−4 | Smooth orbital overlap deficit 8.90e−7, smooth core gradient error 5.13% |
| H Gaussian, `c=0.4` | −1.06e−6 | +6.68e−2 | Point-reference valence gradient error 16.8% |
| He Gygi, higher p | +1.19e−6 | −6.18e−4 | Psi4 valence density error 0.086%, core density error 16.2% |
| Be Gygi, refined p | −5.84e−6 | −1.97e−3 | Psi4 valence gradient error 0.42%, core gradient error 66.5% |
| H₂ Harrison, `c=0.4`, higher p | unavailable | +9.78e−5 | The point reference is the numerical Sundholm total at 1.4 bohr |

The expanded H case used 226,981 coefficients per orbital, 14 local
quadrature points per element axis, a 12-bohr half-box and a
`2e−8` residual tolerance. The corresponding relative core gradient
errors were 0.074% against the analytic smooth orbital and 66.4% against
the analytic point orbital. Accurate energy can coexist with a substantially
different core. The He and Be smooth calculations likewise agree more closely with
the point references in the valence region than in the core. Their HelFEM
same-model energy agreement is approximately 1.2 and 5.8 microhartree.
The corresponding occupied-energy and radial-maximum deviations are in
`comparison.csv`; the radial sample spacing of the HKQM peak finder
limits the meaningful radial precision.

For H₂, the fixed `c=0.26` case gave −1.133486581 hartree before splitting
the two central elements at the nuclear coordinates and −1.133751430
hartree after refinement, with point deviations of +0.0001430 and
−0.0001219 hartree. Yanai et al. reported a roughly 0.1 millihartree
regularization effect at this width and bond length. The change under
refinement exceeds that estimate. These data preserve the historical
parameters and show the remaining numerical sensitivity; the historical
source supplies a smoothing-effect estimate rather than a tabulated
absolute same-Hamiltonian energy. The refined calculation still shows
7.7% relative core-gradient disagreement with the Psi4 point reference
and much larger differences for some profiles near the other nucleus.
Molecular probe regions are defined relative to the originating nucleus,
so an outer probe on one center can approach the core of another.
[Yanai et al., Section III](https://doi.org/10.1063/1.1768161) and
[Sundholm point energy, as cited in Table 3](https://qcri.or.jp/lab/wp-content/uploads/2011/07/r041.pdf).

## Solver, metric and cost comparisons

The matched He Gygi direct and nested runs converged to a total energy
difference of `7.5e−11` hartree on the 15,625-coefficient grid. They took
76 direct sweeps and six nested sweeps, with different work per sweep.
The noninteracting seed path took 48 direct sweeps after the initial
eigensolve and retained agreement with the Gaussian-start result to
`5e−13` hartree. The initial solve took approximately one second in
that run. The same-grid lumped He and H₂ total energies changed by
−0.00467 and +0.01786 hartree respectively, with both solvers meeting the
differential residual target. At these resolutions the discrete mass
choice has a measurable effect even after solver convergence.

Doubling the H auxiliary kernel counts changed the energy by about
`7e−16` hartree in the matched `a=2` test. Tightening the differential
residual target from `2e−5` to `1e−7` changed its energy by
approximately `3e−10` hartree. The error on the middle box is dominated
by the spatial representation for this case. The FP32 H calculation
converged with a `1e−3` differential target and a point energy error
around `3.1e−5` hartree. The FP64 high-order reference used about
7.35 MB of reported scratch and took 140 seconds on the shared host.
Exact local values are reused within the workspace cap. Higher quadrature
and larger boxes can exceed the sample-cache budget, so the recorded solve
times include changes in sampling cost as well as iteration counts.

## Observed accuracy and implications for grid selection

The full threshold table groups the five requested energy levels by
system, nuclear model and reference type. It also reports selected
smooth-orbital overlap and density thresholds. A dash in the subset below
means no qualified case reached that level. The CSV distinguishes
unresolved references and solver failures from qualified runs that missed
a target. DOFs are per spatial orbital.

| System and model | Reference | 1e−4 hartree | 1e−5 hartree | 1e−6 hartree |
| --- | --- | ---: | ---: | ---: |
| H Gygi | Smooth and point energy | 15,625 | 50,653 | 226,981 |
| H Harrison | Smooth radial | 35,937 | — | — |
| H Gaussian | Smooth radial | 15,625 | 15,625 | — |
| He Gygi | Smooth HelFEM | 50,653 | 50,653 | — |
| Be Gygi | Smooth HelFEM | 68,921 | 68,921 | — |
| H₂ Harrison | Point HF | 50,653 | — | — |

The smoothing-length and basis resolutions differ even among the tight
same-model results. The expanded H Gygi case used a maximum neighboring
spacing of 0.1172 bohr within its 0.5-bohr smoothing window, a spacing to
width ratio of 0.234. The higher-p He Gygi case had the same largest
spacing within a 0.25-bohr window, a ratio of 0.469. The refined Be Gygi
calculation had a spacing of 0.04583 bohr within 0.125 bohr, a ratio of
0.367. These configurations provide candidates for follow-up tests.
They also suggest modeling the box padding, local quadrature and the
strongest nucleus separately when selecting trials. The table measures
energy under the studied Hamiltonians. Core and valence gradients can
require different resolutions.

A reasonable first trial for smooth H under this protocol is the
middle 25³ grid at Gygi `a=2` for several tens of microhartree in energy.
For He and Be at the same sharpness, the demonstrated smooth-model
microhartree-scale accuracy used higher p or smaller core elements.
For H₂, the different placement, quadrature and mass results give a
wider numerical spread than moving from a finite-basis point benchmark
to the numerical point energy. Narrow widths call for a matched
placement and quadrature sweep before interpreting near-cancellation
of point energy errors. The next selection study can use
`spacing_over_smoothing`, `Z_core_spacing`, measured layer mass and
the occupation-specific orbital extent together.

## Verification

The baseline had 463 passing assertions on Julia 1.13.5. The final package
source at `d9c9343c3c7bb6e0fcb6020e42b2631c60925e14` passed all 690
assertions on Julia 1.10.14 and 1.13.5, including 227 new checks.
The command was `julia --project=. test/runtests.jl`, using a separately
resolved Julia 1.10 manifest in a temporary copy. Julia 1.13 used a
writable temporary depot with `--pkgimages=existing`, since the system
depot is read-only. The standalone H and H₂ example converged, and the
Documenter build completed locally. The standard tests use no external
electronic-structure code.

The mathematical checks include point nuclear repulsion and translation,
unitful input through a minimal AtomsBase implementation, the three nuclear
models, Gaussian charge sign and normalization, analytical and discrete
matrix elements, exact and lumped Hermiticity, complex coefficient actions,
FP32 and FP64 electronic solves, precision-preserving radial evaluation,
rank detection and the benchmark record schema. The pre-existing M1–3 tests
remain part of the same suite.
