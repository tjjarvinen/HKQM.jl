# Six-center Gaussian ring

Six attractive Gaussian wells lie at angles ``2\pi k/6`` on a radius of
2.2 bohr in the xy plane. Each has depth 5 hartree and Cartesian exponents
(0.65, 0.65, 0.85) bohr⁻². The six electrons occupy three spatial orbitals.
The seeds are a symmetric Gaussian combination and the lowest cosine and
sine angular combinations. The external potential decays to zero, and the
field is parallel to +z with the gauge origin at the ring center.

This model illustrates a ring current in an arbitrary external potential,
inspired by the molecular ring currents studied for benzene. It has no
explicit nuclei or atom-centered orbital basis. Comparison with benzene is
qualitative. [Review of molecular current calculations](https://doi.org/10.1002/wcms.1270)

![Calculated B3LYP current response on the Gaussian ring midplane](assets/gaussian-ring-b3lyp.png)

The 33³ exact-mass B3LYP calculation gives clockwise current in the xy
plane for a +z field perturbation. Arrow color shows the signed azimuthal
response in atomic units. Orange points mark the wells. After 105 response
sweeps the tangent residual was about 2 × 10⁻⁸ hartree and the cut flux
was −12.92 nA/T. RHF on the same grid gave −13.00 nA/T. Refinement from
25³ changed the two net fluxes by about 0.2 nA/T. The larger numerical
targets remain pending.

## Run a setup check

From the package root, run the 15³ smoke case. It stops after a few SCF
sweeps and skips the response.

```sh
julia --project examples/magnetic-ring.jl --smoke
```

## Reproduce the illustrated response

In a Julia session started from the package root, load the example
functions. Use four elements and nine nodes per element to reproduce the
measured 33³ case. The response step uses a shift of −3 hartree and damping
of 0.55.

```julia
include("examples/magnetic-ring.jl")

ring = magnetic_ring(;
    nelements=4,
    npoints=9,
    iterations=105,
    response_shift=-3,
    response_damping=0.55,
)
```

The default functional is Libxc's VWN-RPA B3LYP with 20% full-range exchange.
Pass `method=:rhf` for HF or `functional=:blyp` for B88 exchange with LYP
correlation. A compatible converged HF result can be passed as
`initial_states`. Continue with [Magnetic currents](magnetic-calculations.md)
to inspect `ring.response`, or [Visualization](visualization.md) to plot
and export it. The measured B3LYP solve and VTK export took about six
minutes and peaked at about 1.4 GiB before plotting.

## Plan a larger run

The default target uses a 12-bohr box, 16 elements per axis, nine local
Lobatto nodes, Float64, exact mass and the default 124-point auxiliary rule
with tail correction. Use the planner to build the 129³ grid and inspect
the storage estimates.

```sh
julia --project --threads=8 examples/magnetic-ring.jl --plan
```

Omit `--plan` to solve, add `--rhf` to select HF, or add `--vtk` for
field export. Set `HKQM_RING_ELEMENTS=32` to plan the 257³ refinement.
See the [validation report](https://github.com/tjjarvinen/HKQM.jl/blob/master/development/reports/milestone9-results.md)
for achieved sizes, timings and pending convergence checks.

## Inspect the current

Before using the field, check `ring.residual_check`. The driver logs
SCF status, occupied energies, orthogonality and boundary coefficients.
It also records the primal and tangent residuals, net and signed flux,
moment column and continuity. Increase `iterations` at fixed grid to
test response iteration error. Then vary the grid and box separately.
Use `components=true` or `--components` to check the sums over current
components and occupied groups. Export requires a passed residual check.

The flux plane is `y=0`, from the origin to the +x box face and over
the full z range, with normal +y. For a +z perturbation, negative net
flux through this half-plane is consistent with diatropic circulation.
The split by normal flux on this plane differs from the split of
azimuthal circulation throughout the box.

See [Visualization](visualization.md) for the VTK and Makie workflow.
