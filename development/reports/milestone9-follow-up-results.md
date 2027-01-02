# Milestone 9 follow-up results

The starting commit was `bd11b95`. The follow-up rewrites the package
[README](../../README.md), the practical guide and five theory chapters,
and the four [standalone examples](../../examples/). The published manual
explains the modern API directly, including grid and coefficient units,
mass projection, molecular initialization and restarts, current response
and physical face flux. The examples index uses the existing
`magnetic-ring/` documentation URL so the ring illustration still has
a public destination.

The original M9 CLI and the M7/M8 helper models were retained byte for
byte in [magnetic-ring-m9.jl](../examples/magnetic-ring-m9.jl) and
[magnetic-models.jl](../examples/magnetic-models.jl). The M7 benchmark,
archived M7 driver, CPU/GPU regression includes, M9 launcher and M9
finite-field reproduction now use those paths. The original measurements
and instructions remain in the development records.

The public text now distinguishes native-coordinate callbacks from
bohr-based magnetic and atomic callbacks, positive kernel actions from
the normalized PDE inverse, and Libxc's per-electron `zk` from the energy
density `rho * zk`. The examples check SCF and response residuals before
reporting properties. The one-electron result uses
`diagnostics.differential_residuals`. The molecular response snippet
sets the initial reference check to match its HF residual criterion.
The GPU script checks that AMDGPU enumerates a device before creating
device arrays. Source edits are limited to the public isolated-solver and uniform
response docstrings.

## Validation

CPU examples and manual snippets used Julia 1.13.6 and a project in
`/tmp` with the edited checkout developed locally, direct dependencies
for the imports, and downloaded-style standalone copies of the examples.
AtomsSystems 0.1.2 resolved with AtomsBase 0.5 and provided the isolated
geometry for the README's automatic-grid calculation.

| Check | Result |
| --- | --- |
| README Gaussian well | Bound energy −1.92863840 hartree, differential residual 1.81 × 10⁻⁶ hartree. |
| README H₂ | Automatic grid with 2-bohr target width, 6-bohr padding and five local nodes. Harrison RHF total −1.12219017 hartree, residual 1.69 × 10⁻⁵ hartree. |
| Standalone Poisson and Helmholtz | On 25³ nodes, maximum errors 0.00307886 bohr⁻¹ and 0.0203711, and relative weighted L² errors 0.000189057 and 0.00569147. |
| Standalone H₂ | On the explicit nonuniform grid, RHF and B3LYP totals −1.13176123 and −1.17865494 hartree. B3LYP number density integrated to 2.000000000000006. |
| Practical guide | Executed grid/state/field/operator and Green snippets, molecular RHF and B3LYP restart, finite-field current, uniform and custom magnetic response, contributions and flux, automatic grid and memory estimate, and CairoMakie and VTK snippets. An independent binary read checked the guide export's three axes, finite arrays, vector ordering and response metadata. |
| CPU regression and optional plotting | `test/runtests.jl` passed 1,343 assertions including all 140 M7 tests. `test/test-milestone8-makie.jl` passed 20 CairoMakie checks. |
| M9 reproduction | The launcher reproduced the 15³ setup check with five B3LYP sweeps and no response. The finite-field script reproduced −12.80330766 nA/T by central difference on the 25³ RHF grid. |
| Documenter | Built all 12 pages and checked generated navigation, internal anchor targets and the illustration. KaTeX rendered 188 displayed and inline formulas from the five theory pages. Local deployment was skipped. |

## Rerun of the public magnetic ring

The public B3LYP script ran the 12-bohr, four-element, nine-node per
element exact-mass case in Float64. It used the 124-point auxiliary rule,
the leading tail correction, shift −4.5, damping 0.45 and SCF residual
tolerance 2 × 10⁻⁷ hartree. Response ran 105 sweeps at shift −3 and
damping 0.55 with a +z perturbation about the ring center.

| Diagnostic | Rerun |
| --- | ---: |
| SCF sweeps | 109 |
| SCF residual (hartree) | 1.92473 × 10⁻⁷ |
| Electronic energy (hartree) | −10.00867158 |
| Occupations | 2, 2, 2 |
| Final response primal residual | 9.42514 × 10⁻¹² |
| Final response tangent residual | 2.05224 × 10⁻⁸ |
| Signed +y flux (nA/T) | −12.91668243 |
| Nodal divergence L² (native scale) | 0.01442931 |
| zz moment derivative (atomic units) | −7.07234650 |

The flux uses y = 0, x from 0 to 6 bohr and z from −6 to 6 bohr.
The run reproduced the historical B3LYP pilot at the reported precision.
GNU time recorded 5:44 elapsed and 1,561,304 KiB maximum RSS (1.49 GiB)
with two Julia threads and one BLAS thread. The elapsed time includes
compilation and concurrent validation in a workspace limited to one
CPU's worth of scheduling. The historical 33³ RHF case gave −13.00298
nA/T. It was not repeated for this follow-up. The 33³ result is an
external-potential pilot with finite-basis current divergence. No
129³ or 257³ reference-plus-response calculations were attempted.

## Validation limits

The AMDGPU example's explicit dependencies resolved and its imports
loaded. HIP returned `hipErrorNoDevice` during device enumeration. Device SCF,
staged XC transfers, and native GPU Libxc execution remain untested.
CairoMakie and independent binary VTK checks ran locally. Interactive
Makie backends and the ParaView GUI were outside the local validation.
Published links retain the configured GitHub repository and docs targets.
The rendered local site was verified, with live hosted URL checks limited
by network access here.
