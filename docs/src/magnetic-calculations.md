# Magnetic calculations and current response

The Galerkin interface is in `HKQM.QuantumSystem`. Import the modern
grids from `HKQM.HelmholtzKernel`. The legacy `vector_potential` and
`HamiltonOperatorMagneticField` pair uses the earlier sign convention.
Use `uniform_vector_potential` with `MagneticHamiltonian` for the
conventions in this guide.

```julia
using HKQM: UnitfulAtomic, @u_str, uconvert
using HKQM.HelmholtzKernel, HKQM.QuantumSystem

grid = ElementGridSymmetricBox(5.0u"bohr", 2, 6; mass_matrix=:exact)
V = LocalPotential((x,y,z) -> -7exp(-(.25x*x + .35y*y + .4z*z)))
h = HamiltonOperator(V)
seed = gaussian_orbitals(grid, (CartesianGaussian((0,0,0), 1.0),))
options = (; shift=-5, damping=.7, residual_tol=1e-8, maxiter=500)
ref = rhf(h, seed; options...)
B = (0u"T", 0u"T", 100u"T")
A = uniform_vector_potential(B; origin=(0,0,0))
magnetic = MagneticHamiltonian(h, grid, A)
finite = rhf(magnetic, ref.occupied; options...)
j = current_density(magnetic, finite)
moment = orbital_magnetic_moment(j)
```

The example uses a Gaussian attraction well. For this grid the local potential
receives native coordinates in bohr. `MagneticHamiltonian` always passes bohr
to vector-potential callables, independently of grid units. It also accepts
a tuple of three real grid-shaped arrays or three compatible scalar operators.
Numeric vector-potential coefficients are measured in `ATOMIC_VECTOR_POTENTIAL`
(ℏ/(e a₀)). Equivalent Unitful quantities, such as T⋅m, are accepted.
`uniform_vector_potential` implements **A = B × (r − origin) / 2**.
Numeric magnetic fields use `ATOMIC_MAGNETIC_FIELD` (ℏ/(e a₀²)) and
numeric positions use bohr. General vector potentials can have nonzero
divergence. The Hamiltonian snapshots the sampled field on construction.

For the electron, the kinetic momentum is **p + eA** in SI and **p + A** in
atomic units. The general convention is **p − qA**. With **A → A + ∇χ**
the corresponding orbital acquires the phase **exp(iqχ/ℏ)**. The linear
weak form pairs a test function with the differentiated trial and pairs the
differentiated test with the trial, with conjugate coefficients. The exact
metric uses element Gauss–Legendre quadrature and an exact mass solve.
Increase `quadrature` for rapidly varying potentials or high-order products.
The lumped metric uses Lobatto quadrature. Shared element traces are assembled
before projection. Finite-basis and finite-box errors affect equivalence
between gauges. For comparison with the expanded strong differential form,
use localized orbitals or account explicitly for boundary terms.

Use `eigensolve(magnetic, seeds)` for the one-particle equation or
`dft(magnetic, seeds; functional=xc)` for restricted LDA, GGA or global hybrid
DFT. The RHF and DFT energy decompositions include a `magnetic` term. Both
restricted solver strategies accept magnetic fields. Electron-count
initialization uses the magnetic one-electron Hamiltonian. Conventional
DFT uses electron density and its gradient through Libxc. The free-space
Helmholtz kernel remains the update preconditioner and its shift is independent
of magnetic terms. For confining examples a constant energy offset can be
used if applied consistently to computed and reference energies. Magnetic
solves default to reporting finite-box convergence unless an explicit
`exterior_energy` is supplied. The usual field-free threshold remains zero.

## Fixed-iteration derivatives

```julia
response = uniform_magnetic_response(h, ref; direction=(0,0,1),
    iterations=40, shift=-5, damping=.7)
jBz = current_response(response)
column = magnetizability(response)
for r in cartesian_magnetic_response(h, ref; iterations=40, shift=-5, damping=.7)
    println(magnetizability(r))
end
```

For uniform response, **B(λ) = B₀ + λ direction**. By default **B₀ = 0** exactly.
The derivative retains the magnitude of the perturbation direction. Each derivative column
contains **∂jₐ/∂Bᵦ** for the selected direction and its physical scale has
units of current density per magnetic field. `cartesian_magnetic_response`
yields x, y and z columns one at a time. `combine_currents` contracts these
columns against numeric direction coordinates or assembles other linear
combinations of fields with equal scales.

For a general response define `A(x,y,z,λ)` and call
`magnetic_response(h, converged_reference, A, λ₀)`. The reference orbitals
must satisfy the Schrödinger or SCF residual with that same vector potential
at **λ₀**. Converge the finite-field solution first for nonzero references.
Set `parameter_scale` to the physical size of one unit of the numeric
parameter when appropriate. For DFT pass the same `functional` object or
configuration used in the converged run. Also pass any nondefault product
or XC quadrature, interaction or tail-correction settings. For a law with
several parameters, use a closure to vary one coordinate or a chosen
direction through the reference parameter vector. `quadrature`
controls the magnetic element quadrature and `product_quadrature` controls
the restricted Hartree/exchange products.

The initial coefficients are constant with respect to λ. Each update
differentiates the metric-orthonormalized residual step including Hartree,
exchange and semilocal XC. The calculation retains the requested iteration
count, shift and damping. It avoids canonical rotations and eigendecompositions
in the differentiated loop. `response_states` extracts primal or tangent
orbitals and `response_energy` returns the numerical energy components and
derivatives. Check `response.history` for the primal and tangent residuals,
and compare physical currents and moments over increasing iteration counts.
A finite count can give an unconverged derivative even from a well-converged
reference. An unstable response iteration or ambiguous frontier occupation
can prevent convergence. The occupied block alone does not determine the
gap to an uncomputed virtual orbital.

On devices use the same array backends as M6 and choose native or explicitly
staged XC. Magnetic sampling of host callables occurs during construction.
Nodal inputs, tensor contractions, orbital updates and field analysis use
the grid's backend. Libxc must supply second derivatives for first-order
self-consistent DFT response. See the [GPU guide](gpu-electronic-structure.md)
and [M7 results](milestone7-results.md) for validation status.

## Charge current and analysis

The exported field `CurrentField(grid, (jx,jy,jz))` also accepts arbitrary
real nodal data. Its values are stored in native x/y/z indexing and a scale
converts the numerical values into physical units. For finite fields the
default scale is eℏ/(mₑa₀⁴). In electronic atomic units the paramagnetic
contribution is **−Σ fᵢ Im(ψᵢ*∇ψᵢ)** and the diamagnetic contribution is
**−ρA**. Both use the same element projection as the Hamiltonian. By default
the occupation is one for each single-particle eigenstate and two for each
restricted occupied spatial orbital. Select a component with
`component=:paramagnetic` or `:diamagnetic` and an occupied orbital with
`orbital=i`. Individual orbital currents depend on the occupied representation.
Gauge transformations redistribute the para/dia parts. Total physical current
is invariant in the continuum limit.

`current_divergence` returns a nodal field per bohr and
`current_continuity` gives its active-metric L² norm and max magnitude.
Shared nodes use the existing averaged gradient trace.
`orbital_magnetic_moment` integrates **(r − origin) × j / 2** in the active
metric. `magnetizability` applies that integral to a magnetic derivative
field. `azimuthal_current(j, axis; center)` returns signed local circulation
about the chosen axis. For an axis parallel to the applied field or
perturbation, negative denotes locally diatropic circulation and positive
denotes locally paratropic circulation. These signs describe local circulation.

```julia
# +y face through the origin on a two-element y axis.
flux = current_flux(jBz, 2, 2; elements=(2:2,1:2))
flux_nA_per_T = uconvert(u"nA/T", flux)
```

Face indices start at the lower box boundary. Transverse element indices
are in Cartesian order and select a contiguous rectangle of faces.
`sign=-1` reverses the normal. Each element contributes its trace quadrature
weights, including its share of weights at abutting edges.

## Figures and ParaView

```sh
julia --project examples/magnetic-ring.jl
```

The driver writes a rectilinear VTK file for each converged ring and a
companion metadata file. Set `HKQM_MAGNETIC_OUTPUT` to select the destination.
In a Julia environment containing HKQM and CairoMakie, append `--plot` to
save an in-plane vector plot over signed circulation and a 3D orbital view.
`examples/current-makie.jl` exposes the plotting functions for any
`CurrentField`. The plane is selected by nodal index and `stride` controls
decimation on the original Cartesian coordinates.

In ParaView, open a `.vtr` file and choose **Apply**. Add **Slice** at the
plane of the ring and use **Glyph** with **Orientation Array** set to
`response_Bz` or `orbital1_Bz`. Select **azimuthal_Bz** for scalar coloring.
The axes are in bohr and the metadata file records the units and scales.
The exporter accepts selected vector and scalar nodal fields in one file.
