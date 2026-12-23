# Milestone 4 reproducibility

Run the following commands from the package root. The Julia drivers only
use package dependencies and standard libraries.

```sh
julia --project -t2 benchmark/milestone4.jl potentials /tmp/m4-potentials.toml
julia --project -t2 benchmark/milestone4.jl quick /tmp/m4-quick.toml
julia --project -t2 benchmark/milestone4.jl extended /tmp/m4-runs.toml
julia --project -t2 benchmark/milestone4.jl refinement /tmp/m4-runs.toml
julia --project -t2 benchmark/milestone4.jl additional /tmp/m4-runs.toml
julia --project -t2 benchmark/milestone4.jl extended /tmp/m4-single.toml he-gygi h2-historical-width
```

The main workload also has a `representative` preset. The `refinement` preset
uses smaller fixed update steps on matched h/p sequences and on selected
sharp or high-order cases that stalled in the primary sweep. Append to an
existing file to resume by run ID. Use a fresh file for a replicate. The
callable equivalents are `milestone4_potential_checks(T)`,
`milestone4_case(job)`, and `milestone4_study(jobs;output,on_result)`.
The timing in a new Julia process includes first-use compilation. The
record separates setup, the grid and kernel build, parameter resolution,
Gaussian seed construction, solve wall time and internal solver measurements.
Allocated bytes are cumulative allocator traffic, and workspace bytes are
the solver's reported scratch estimate. Neither is a peak RSS measurement.

## Independent references

Use Python 3.11 or newer. The checked point-Coulomb data used Psi4 1.11 with
one thread. One reproducible environment is
`micromamba create -n hkqm-psi4 -c conda-forge psi4=1.11 python=3.12`.
The script runs the conventional direct SCF algorithm with tight integral,
energy and density convergence, fixed bohr coordinates and C1 symmetry.
It uses RHF for even shells and one-electron UHF for the doublets. It
checks the energy decomposition against the SCF energy, and records the
occupied eigenvalues, energy components, common Cartesian density samples
and central-difference density gradients. The density-gradient step is
`1e-4` bohr. The shipped basis sequence is cc-pVTZ, cc-pVQZ and cc-pV5Z.

```sh
m4repo=$(pwd)
m4scratch=$(mktemp -d)
(cd "$m4scratch" && micromamba run -n hkqm-psi4 python "$m4repo/benchmark/milestone4-psi4.py")
python benchmark/milestone4-radial.py
python benchmark/milestone4-summary.py
python benchmark/milestone4-summary.py --plot-dir /tmp/m4-plots
```

The independent radial driver uses NumPy and SciPy. It solves the l=0
radial tridiagonal eigenproblem on two extents and three spacings, and
extrapolates the leading second-order spacing error. The radial CSV
preserves the unextrapolated energies. Plots optionally require Matplotlib.
Psi4 writes its process timer in the working directory, which the subshell
keeps in temporary storage. For smaller reference runs, select systems with `--systems He H2 Be` and
specify a separate `--output` file. The paper and supporting-information DOI
in `literature.toml` identify the rounded HelFEM entries. The literature
smooth total energy is the sum of the reported point total and signed
regularization difference.

## Data layout and units

| File | Contents |
| --- | --- |
| `systems.toml` | Exact bohr geometry, atom symbols and atomic numbers, and integer physical charge. |
| `runs.toml` | One `[[run]]` per attempted case, including unconverged values and failure reasons. |
| `potential-checks.toml` | Independent mathematical checks of the smooth radial models in FP64 and FP32. |
| `psi4.jsonl` | One basis calculation per line, including reference ID, actual configuration and successive basis energy differences. |
| `radial.csv` | Independent smooth-H references at each width, extent and spacing. |
| `literature.toml` | Verified point and same-model observations and their source locations. |
| `comparison.csv`, `thresholds.csv` | Reproducible signed deviations and lowest tested DOF satisfying each accuracy level. |

Each HKQM calculation records its exact numerical axis boundaries and
per-element polynomial degrees. The grid's unique DOF product counts a
shared Lobatto endpoint once along each axis. `local_resolution` is nested
by physical nucleus and axis. At a shared interface the element list
contains both neighboring elements. The bracketing spacing is taken just
to the right of a node; left and right spacings are stored separately.
The smoothing and core maximum spacings include any node interval
intersecting the specified half-width on either side of the nucleus.
Core half-width is `1/Z` bohr, and the smoothing half-width is the resolved
`c` or `1/(a*Z)`. Clearances use the outer faces of each axis.

The outermost element on either end of any axis defines the boundary
layer. `boundary_inner_faces_bohr` stores its inner faces. Integrating a
layer indicator against the orbitals gives the boundary fraction. The
lumped quadrature includes nodes on the layer's inner face. The maximum
boundary density is sampled at grid nodes. Density and gradients use the
occupied sum with the solver's occupation. Profile coordinates are
centered on the specified atom. Gradients are reconstructed from the
existing element derivative matrix and element interpolation. At a shared
interface the left element supplies the derivative. The s-shell radial
maxima use the maximum of r² times the orbital density from a 241-point
uniform radius grid. For Ne the p-block maximum uses the sum over all three
occupied p orbitals. This profile estimator has much coarser radius
resolution than the literature tables.

Energies and absolute residuals are in hartree, density in electrons per
bohr cubed, and field gradients in electrons per bohr to the fourth.
Hartree and exchange columns are spin-weighted energy contributions;
exchange is negative. The occupied energies are canonical Ritz energies.
For one electron the interaction terms are zero. Missing TOML fields and
blank CSV cells denote unavailable data.

`comparison.csv` reports HKQM minus the independent same-model or point
reference, and also the regularization difference when both references
exist. The Psi4 comparison remains a finite-basis point result. The
absolute QZ–5Z difference is used as a screening indicator where no
higher-accuracy point reference is available. The indicator is an
empirical basis sensitivity measurement. The threshold script accepts
converged cases with a differential residual squared below one tenth of
the target, as a numerical screening criterion. It also requires that
absolute deviation plus the documented reference uncertainty fit the
target. Unresolved cells have no qualified reference or solver result.
Internal self-convergence columns use the most resolved converged run at
matching geometry, box, smoothing, precision and metric. They indicate
changes under refinement and do not enter the independent error thresholds.
The primary ordering is smallest DOF; recorded solve times include
compilation and any shared host load. For spatial thresholds, the relative
sample L2 errors aggregate either core points with `Zr ≤ 0.53` or the
remaining sampled valence region. The same-model analytic orbital metric
uses one minus the magnitude of the discrete normalized overlap.

The published `extended` dataset retains the Ne `a=4` time-budget stop.
The other expensive extended cases after that stop have equivalents or
targeted variants in `refinement` and `additional`. To mirror the recorded
workload, pass the completed run IDs for each preset or run the isolated
case selections of interest. A time-budget row has the requested settings
and an elapsed lower bound, with energy and residual fields absent.
