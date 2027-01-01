# Magnetic currents

## Check the response before using the field

Continue with the `ring` result from the [six-center ring tutorial](magnetic-ring.md).
The driver calls `uniform_magnetic_response` on the converged field-free
reference. The result-only interface reuses its Hamiltonian and SCF settings.
Here the field points along +z.

```julia
ring.residual_check || error("Check the SCF and response residuals before using the current")
response = ring.response

initial_residuals = first(response.history)
final_residuals = last(response.history)
(; initial_residuals, final_residuals)
```

The history records the primal and tangent block residuals and metric
orthogonality. Compare several response iteration counts to check whether
the properties have stabilized.

## Inspect contributions to the current

First extract the total response and the contribution from orbitals 2 and
3. The orbital selection retains the occupations of those orbitals.
Use the total field to evaluate continuity and the response to +z to
obtain the z column of the magnetizability tensor.

```julia
current = current_response(response)
orbital_group = current_response(response; orbital=[2, 3])

continuity = current_continuity(current)
magnetizability_column = magnetizability(response)
(; continuity, magnetizability_column)
```

The paramagnetic and diamagnetic terms are gauge-dependent contributions
to the total. The azimuthal projection measures the local circulation of
the total around the chosen axis. For a +z perturbation, its negative
part is locally diatropic.

```julia
paramagnetic = current_response(response; component=:paramagnetic)
diamagnetic = current_response(response; component=:diamagnetic)

diatropic, paratropic = split_circulation(current; axis=(0, 0, 1))
```

## Integrate through the ring cut

The cut is the half-plane at y=0, with x from the center to the +x box face
and z from the lower to the upper box face. These coordinates apply to
the 12-bohr tutorial box.

```julia
half_plane = ((0u"bohr", 6u"bohr"), (-6u"bohr", 6u"bohr"))
flux = current_flux(current; axis=:y, position=0u"bohr", ranges=half_plane)
flux_nA_per_T = uconvert(u"nA/T", flux)
```

The face and both transverse ranges must coincide with element boundaries.
The normal points in the positive axis direction unless you set `sign=-1`.
Use `component=:positive` or `:negative` to integrate only the corresponding
part of the signed normal trace. The face quadrature uses the element
data, while plots interpolate nodal samples for display.

## Calculate a finite-field current

A derivative current has an extra inverse-field unit. To calculate the
charge current density at a specific field, continue from the
[one-electron example](electronic-structure.md#Define-a-custom-one-electron-Hamiltonian).
Construct its magnetic Hamiltonian at 100 T and use the field-free
solution to seed the finite-field solve.

```julia
field = (0u"T", 0u"T", 100u"T")
magnetic_hamiltonian = MagneticHamiltonian(hamiltonian, grid; magnetic_field=field)

field_solution = eigensolve(
    magnetic_hamiltonian, 1;
    grid,
    initial_states=bound_state,
    shift=-4.5,
    damping=0.7,
    residual_tol=2e-6,
    energy_tol=nothing,
    subspace_tol=nothing,
    verbosity=0,
)
isconverged(field_solution) || error("Finite-field solve terminated with $(field_solution.status)")

finite_current = current_density(magnetic_hamiltonian, field_solution)
```

For a custom field law use `magnetic_response(hamiltonian, reference, A, parameter)`
with a reference converged at that parameter and the matching solver settings.
See the [magnetic theory](magnetic-theory.md) for signs, gauge and units.
