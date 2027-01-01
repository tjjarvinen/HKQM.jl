# Magnetic calculations

## Calculate a finite-field current

Continue from the [custom Hamiltonian and bound state](@ref "Solve a custom Hamiltonian").
In the symmetric gauge, the vector potential is half the cross product of the uniform field with displacement from
the gauge origin. The default particle is an electron, so its kinetic
momentum is p + eA. Supply Unitful fields in tesla or numbers in atomic
units of magnetic field. Numeric gauge-origin coordinates are in bohr.

```julia
field = (0u"T", 0u"T", 100u"T")
origin = (0, 0, 0)
A = uniform_vector_potential(field; origin)
magnetic_hamiltonian = MagneticHamiltonian(hamiltonian, grid; magnetic_field=field, origin)
field_solution = eigensolve(magnetic_hamiltonian, 1; grid,
                            initial_states=bound_state, bound_controls...)
isconverged(field_solution) || error("Finite-field eigensolve stopped with $(field_solution.status)")
finite_current = current_density(magnetic_hamiltonian, field_solution)
```

You can also pass a vector-potential callable such as `A` as the third
argument. These callables receive bohr coordinates and return vector
potential in atomic units or equivalent Unitful quantities. The resulting
field is charge current density and can be expressed in A/m².

## Differentiate at a reference field

Use a converged reference on the same Hamiltonian. For the custom
one-electron problem above, differentiate at zero field along +z.

```julia
direction = (0, 0, 1)
response = uniform_magnetic_response(bound_state; direction, origin, iterations=70)
final = last(response.history)
max(final.primal_residual, final.tangent_residual) <= 2e-6 ||
    error("Check the magnetic response residuals before using the current")
current = current_response(response)
continuity = current_continuity(current)
moment_derivative = magnetizability(response)
```

For the molecular RHF result from [the molecular calculation](@ref "Run RHF and restart with DFT"),
start with the same axis. Set the initial reference-residual check to
match the converged HF tolerance.

```julia
molecular_response = uniform_magnetic_response(
    hf; direction, iterations=70, reference_tol=2e-5,
)
molecular_final = last(molecular_response.history)
max(molecular_final.primal_residual, molecular_final.tangent_residual) <= 2e-6 ||
    error("Check the molecular response residuals")
```

The result-only interface also works with the isolated DFT result or
a converged custom RHF or DFT result. It restores the Hamiltonian and
interaction settings from that result. For a nonzero uniform reference
field, converge the reference at that field and use matching field and
origin settings.

For a custom perturbation, pass a vector-potential law that depends on a
scalar parameter. For example, on the custom Hamiltonian above, give the
y component a quadratic spatial dependence. At `λ=0` this matches the
field-free `bound_state`.

```julia
field_law(x, y, z, λ) = (0, λ * x^2 / 2, 0)
custom_response = magnetic_response(
    hamiltonian, bound_state, field_law, 0.0;
    iterations=70, shift=-4.5, damping=0.7,
)
custom_final = last(custom_response.history)
max(custom_final.primal_residual, custom_final.tangent_residual) <= 2e-6 ||
    error("Check the custom response residuals")
```

The returned derivative is per unit of the numeric parameter unless you
supply its physical size with `parameter_scale`. For SCF, pass the
underlying local Hamiltonian and `solver_result(reference)`, use the same
functional for DFT and match the quadrature, interaction and tail settings
of the reference. For a nonzero parameter the reference must reproduce
that same vector potential.

Response uses a fixed number of updates. The primal residual measures the
field-reference equation, and the tangent residual measures its
directional derivative. Check both residuals and repeat with more
iterations to check the property itself. Also check divergence, field
step against finite differences, origin or gauge sensitivity, and
convergence with respect to the box and basis. The orbital magnetic moment
is the volume integral of half the position–current cross product.
Differentiating it along +z gives the z column of the magnetizability
tensor. The directional response current has units equivalent to A/(m² T).

## Resolve and integrate the current

The total charge current includes paramagnetic and diamagnetic terms,
each gauge-dependent. Extract either term or select one orbital or an
orbital group. Orbital contributions include their occupations and
depend on the orbital representation.

```julia
paramagnetic = current_response(response; component=:paramagnetic)
diamagnetic = current_response(response; component=:diamagnetic)
orbital_current = current_response(response; orbital=1)
diatropic, paratropic = split_circulation(current; axis=direction)
```

The azimuthal component measures local circulation around an axis.
For +z, negative azimuthal current is locally diatropic. Face flux instead
integrates the signed normal trace on a specified rectangle. On the
10-bohr custom grid above, integrate through the y = 0 half-plane.

```julia
cut = ((0u"bohr", 5u"bohr"), (-5u"bohr", 5u"bohr"))
flux = current_flux(current; axis=:y, position=0u"bohr", ranges=cut)
flux_nA_per_T = uconvert(u"nA/T", flux)
```

The face and range endpoints must lie on element boundaries. The normal
is +y in this example, with `sign=-1` available to reverse it.
`component=:positive` or `:negative` selects signed parts of the normal
trace at quadrature nodes. With a +z field and this cut, negative flux
corresponds to net clockwise flow through the cut. For another field axis
or geometry, choose a face and ranges that intercept the intended current.
The [six-center ring example](@ref gaussian-ring-example) uses the same
orientation on a 12-bohr box.

See [Visualization](@ref) to display or export the fields, and
[Magnetic response theory](@ref) for the operator and current derivations.
