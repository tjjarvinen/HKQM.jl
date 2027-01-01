# Milestone 5 results

The implementation started from merged master at
e0cd6fe64100b1a322c5968f6865982d6e0794c0. The primary numerical measurements
used dc6f4a0f9381cacad2a980de555550270116d440 on DFT_support. The additional
Be run used 490946f24a65edeceb80d23b32977834d9fa8f77, which adds the test
environment dependency. The final XC-field validation was tested at
cb207c01704b6e4ba1cc6e51bab29b1787cb862b on both Libxc builds.

The original suite passed 690 assertions on Julia 1.13.5. The full
default-backend suite passed 1,044 assertions (690 existing and 354 new)
on Julia 1.13.5 with ForwardDiff 0.10.39 and on Julia 1.10.14 with
ForwardDiff 1.5.1. The latest source
passed the same 354 Milestone 5 assertions with Libxc 7.0.0 and all 414
with Libxc 7.2.1. The two isolated-system examples ran successfully, and
Documenter built the local HTML. The public SCF entry points,
fixed-density and orbital XC utilities, and derivative and precision
conventions are described in the [restricted DFT guide](../manual/density-functional-theory.md).

## Backend and variational verification

The default Julia Libxc.jl 0.3.27 artifact loaded Libxc 7.0.0, with
energy, potential and kernel flags (orders 0–2). The Conda-forge CPU
Libxc 7.2.1 library advertised orders 0–4 for the checked standard
functionals. HKQM accepts orders through three and checks the total
explicit and AD order against the loaded functional's capabilities.
An additional Libxc.jl 0.3.18 / Libxc 6.1.0 smoke test evaluated LDA,
PBE, PBE0, B3LYP and KT2 through second order.
PBE0 and B3LYP use the respective Libxc fractions of 0.25 and 0.20.
The tests compare LDA exchange with analytical derivatives, each GGA
field with a direct Libxc call, and mixed partials with central finite
differences in smooth regions. They check nested and chunked
ForwardDiff derivatives, including the third energy derivative and the
second derivative of the first coefficients. Low-density and zero-gradient
sanity values use the unmodified Libxc defaults. At sigma zero, PBE gave
an energy density of −0.1741098619 hartree/bohr³ for rho=0.31 bohr⁻³ and
zero for rho=10⁻¹⁹ bohr⁻³. The derivative accuracy checks use positive
densities away from those cutoffs.

Both mass conventions passed metric Hermiticity, complex-orbital
phase and occupied-rotation checks, and variational identities on an
anisotropic shared-node grid. A separately implemented Gauss–Legendre
integral of analytical polynomial orbitals verified the discrete energy and
action. Explicit density chain-rule contractions checked the second and third
integrated orbital derivatives and the first variation of the GGA weak
operator using a fixed trial. The measurement dataset covers LDA exchange,
VWN5 LDA, PBE, KT2, BLYP, PBE0 and B3LYP in both metrics. Maximum absolute
first-, second- and third-variation discrepancies between the integrated
energy and the corresponding weak action were 8.9×10⁻¹⁶, 4.5×10⁻¹⁶
and 2.3×10⁻¹⁶ hartree, respectively, in those fixed-state checks.
FP32 coefficient actions and AD retained their types. BigFloat pointwise
evaluation returned BigFloat values using the same FP64 backend. The
original HF regressions exercise the shared no-XC/100% HF path.
Pure DFT recorded zero occupied and trial exchange calls. The PBE0
fixed-block action and energy matched the semilocal integral combined
with 25% of the existing full-range HF exchange.

## Physical SCF and independent references

Primary runs use M4 geometries, the exact metric, degree four elements, and
eight Gauss–Legendre points per axis for nuclear and XC quadrature. The
atomic potential is Gygi a=2, and H₂ uses Harrison c=0.4 bohr at R=1.4 bohr.
Psi4 1.11 used conventional direct restricted SCF, point nuclei, the same
functional definitions, an unpruned 99×590 quadrature and cc-pVTZ/QZ/5Z.
Its DFT XC ENERGY variable is the semilocal term. The tabulated scaled exact
exchange uses a separate conventional JK contraction and the Psi4 functional's
exchange fraction. The largest reference energy-component closure error
was 2.59×10⁻⁹ hartree. Across the 54 references the iteration targets were 10⁻¹¹
hartree for energy and 10⁻¹⁰ for density. The reported cc basis sequence is
independent of HKQM's finite-element basis. For PBE and PBE0 on He and H₂ with
cc-pV5Z, increasing the XC grid to 175×974 changed total energies by at most
4.5×10⁻¹² hartree. The cc-pVQZ to cc-pV5Z basis changes in those same cases
were 1.35×10⁻⁴ to 1.79×10⁻⁴ hartree.

| System | Functional | HKQM total (Ha) | Psi4 cc-pV5Z total (Ha) | HKQM − Psi4 (mHa) |
|:--|:--|--:|--:|--:|
| He | LDA/VWN5 | −2.83456491 | −2.83472760 | +0.163 |
| He | PBE | −2.89217629 | −2.89282946 | +0.653 |
| He | PBE0 | −2.89480665 | −2.89509981 | +0.293 |
| He | B3LYP/VWN-RPA | −2.91421918 | −2.91513557 | +0.916 |
| He | KT2 | −2.93853109 | −2.94105086 | +2.520 |
| H₂ | LDA/VWN5 | −1.13561215 | −1.13746281 | +1.851 |
| H₂ | PBE | −1.16472075 | −1.16667340 | +1.953 |
| H₂ | PBE0 | −1.16714344 | −1.16904148 | +1.898 |
| H₂ | B3LYP/VWN-RPA | −1.17865494 | −1.18068804 | +2.033 |
| H₂ | KT2 | −1.15129283 | −1.15346492 | +2.172 |

All ten primary HKQM solves reached the 2×10⁻⁵ hartree residual target
in 25–74 updates. Point-Coulomb differences combine nuclear smoothing,
finite-element and finite-box error, the remaining SCF error, and the Psi4
basis and quadrature errors. The comparison CSV contains the electronic,
total, HOMO and component deviations, with convergence status. The raw
records include sampled densities and gradients on common Cartesian profiles.
The largest sampled He/PBE density difference was 0.534 bohr⁻³ at 0.117/Z
bohr from the nucleus. It fell below 0.024 bohr⁻³ on the more distant probes.
The corresponding maximum density-gradient difference was 8.18 bohr⁻⁴.
For H₂/PBE0 the largest sampled differences were 0.063 bohr⁻³ and
0.664 bohr⁻⁴. These profile differences include the smoothing of the point
nuclear cusp and the finite-element representation.

### Same-model refinement and SCF behavior

For PBE, raising the local XC rule from 8 to 12 points per axis changed
the He energy by +7.26×10⁻⁹ hartree and H₂ by +1.91×10⁻⁸ hartree. At 12
points per axis, increasing the element polynomial degree from four to five
lowered the converged total energy by 3.48×10⁻⁴ hartree for He and 1.79×10⁻³
hartree for H₂. The first degree-five He run reached the iteration cap with
a residual of 14 hartree. Reducing the damping step from 0.7 to 0.24 converged
the same model and grid in 66 updates.

The exact-metric He PBE direct, nested and noninteracting-seed runs agreed
within 1.5×10⁻¹⁰ hartree. They took 60 direct updates, 13 nested outer
updates and 34 direct updates after noninteracting initialization. Lumped
He PBE converged about 4.61 mHa below the exact-metric result on the same
grid and XC rule, with the established lumped nuclear and Hartree projections.
The FP32 exact-metric run reached its 10⁻³ hartree target with a residual
of 8.74×10⁻⁴ hartree.

Li⁺ and HeH⁺ converged with PBE and PBE0. At their 100-update cap the Be,
Ne and H₂O PBE runs had residuals of 6.87×10⁻³, 2.32×10⁻² and 1.02×10⁻¹
hartree, respectively. Be reached 5.34×10⁻⁵ hartree after 340 updates
and converged in 393 updates at a total energy of −14.62935248 hartree.
In total, 23 of 28 HKQM attempts converged. The comparison omits cross-code
deviations for unconverged values. Psi4 references for the extended set used
cc-pVTZ/QZ. The H, He⁺ and H₂⁺ Schrödinger paths remain covered by the
existing tests.

## Reproduction and example output

Run from the package root.

```sh
julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
OPENBLAS_NUM_THREADS=1 julia --project -t2 development/examples/isolated-dft.jl
OPENBLAS_NUM_THREADS=1 julia --project -t2 benchmark/milestone5.jl core /tmp/m5-runs.toml
OPENBLAS_NUM_THREADS=1 julia --project -t2 benchmark/milestone5-xc.jl /tmp/m5-xc.toml
```

The example reported total energies of −2.8921762926363916 hartree for
He/PBE and −1.1671434362991544 hartree for H₂/PBE0. Occupied Ritz energies
were −0.5795190727984504 and −0.4409167591585546 hartree, respectively.
The fixed-orbital amplitude derivatives of semilocal XC were
−2.6735569882788117 and −1.3614528975037328 hartree. The example prints all
direct energy terms and a differentiated XC operator expectation.

The benchmark presets, raw records, reference commands, and isolated
Libxc override used for third-derivative validation are in the
[benchmark data README](https://github.com/tjjarvinen/HKQM.jl/tree/DFT_support/benchmark/milestone5-results).
