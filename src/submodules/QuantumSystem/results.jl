const SolverResult = Union{EigensolveResult,RHFResult,DFTResult}
const CalculationResult = Union{SolverResult,IsolatedResult}
const RestrictedResult = Union{RHFResult,DFTResult}

"""
    solver_result(result)

Return the underlying eigensolver, RHF or DFT result. For an isolated
calculation, use it to inspect solver status, diagnostics and history.
"""
solver_result(r::SolverResult) = r
solver_result(r::IsolatedResult) = r.solver
"""
    get_states(result)
    get_states(result, grid)

Return the computed states. The one-argument form exposes the stored block.
The grid form copies coefficients to a compatible geometry, element layout
and mass metric, with optional storage or precision conversion.
"""
get_states(r::EigensolveResult) = r.states
get_states(r::RestrictedResult) = r.occupied
get_states(r::IsolatedResult) = get_states(r.solver)
"""
    orbital_energies(result)

Return the final Ritz orbital energies in hartree, in state order.
"""
orbital_energies(r::SolverResult) = r.energies
orbital_energies(r::IsolatedResult) = orbital_energies(r.solver)
"""
    electronic_energy(result)

Return the electronic energy in hartree for restricted or isolated results,
including the applicable electronic interaction energies.
"""
electronic_energy(r::RestrictedResult) = r.energy.total
electronic_energy(r::IsolatedResult) = r.electronic_energy
"""
    total_energy(result)

Return the energy in hartree. For isolated geometries this adds point nuclear
repulsion to the electronic energy.
"""
total_energy(r::RestrictedResult) = electronic_energy(r)
total_energy(r::IsolatedResult) = r.total_energy
"""
    isconverged(result)

Test whether the solver met its convergence and termination criteria.
"""
isconverged(r::SolverResult) = r.converged
isconverged(r::IsolatedResult) = isconverged(r.solver)
get_elementgrid(r::CalculationResult) = get_elementgrid(first(get_states(r)))

# Explicit result transfer returns coefficients on a chosen basis. The
# Hamiltonian and any native Libxc library remain associated with the result.
get_states(r::CalculationResult,grid::ElementGridArray) =
    [QuantumState(grid,s) for s in get_states(r)]

state_block(s::QuantumState) = (s,)
state_block(r::CalculationResult) = get_states(r)
state_block(states::SlaterDeterminant) = states
state_block(states) = collect(states)

snapshot_potential(V) = V
function snapshot_potential(V::ScalarOperator)
    field = V.potential
    field isa ScalarField || return V
    copied = ScalarField(get_elementgrid(field),copy(get_values(field));unit=unit(field))
    return ScalarOperator(copied,unit(V),V.quadrature,V.batch_size,V.max_workspace_bytes)
end
snapshot_potential(V::OperatorSum) = snapshot_potential(V.op1) + snapshot_potential(V.op2)
snapshot_potential(V::OperatorProduct) = snapshot_potential(V.op1) * snapshot_potential(V.op2)
snapshot_potential(V::ConstantTimesOperator) = V.a * snapshot_potential(V.op)

snapshot_hamiltonian(H,V) = H
snapshot_hamiltonian(H::HamiltonOperator,V) =
    HamiltonOperator(V;m=H.T.m,output_unit=unit(H))
snapshot_hamiltonian(H::MagneticHamiltonian,V) =
    MagneticHamiltonian(H.T,V,H.grid,H.plan,H.cells,H.charge,H.coefficient_type,H.metadata)

function restart_settings(r::SolverResult)
    hasproperty(r.diagnostics,:restart) ||
        throw(ArgumentError("result lacks Hamiltonian and solver settings"))
    return r.diagnostics.restart
end

function frozen_options(r::RestrictedResult)
    s = restart_settings(r)
    return (;s.interaction_scale,s.tail_correction,s.product_options...)
end

"""Construct a fixed Fock operator from the last occupied block and settings in a result."""
function fock_operator(r::RHFResult)
    s = restart_settings(r)
    return fock_operator(s.hamiltonian,r.occupied;frozen_options(r)...)
end

"""Construct a fixed Kohn–Sham operator from the last occupied block and settings in a result."""
function kohn_sham_operator(r::DFTResult)
    s = restart_settings(r)
    functional = restore_functional(s.xc_config)
    try
        return kohn_sham_operator(s.hamiltonian,r.occupied;functional,s.xc_quadrature,s.xc_batch_size,
                                  frozen_options(r)...)
    finally
        close(functional)
    end
end

fock_operator(r::IsolatedResult{<:RHFResult}) = fock_operator(r.solver)
kohn_sham_operator(r::IsolatedResult{<:DFTResult}) = kohn_sham_operator(r.solver)

function Base.show(io::IO,::MIME"text/plain",r::CalculationResult)
    show(io,r)
    show_result_details(io,r)
end

function show_result_details(io,r)
    s = solver_result(r)
    print(io,"\n  ",length(get_states(s))," states on ")
    show(io,get_elementgrid(s))
    print(io,"\n  Coefficients ",eltype(first(get_states(s))))
    if s isa RestrictedResult
        print(io,", ",2length(s.occupied)," electrons, residual ",s.diagnostics.residual)
        s isa DFTResult && print(io,"\n  XC mode ",s.functional.mode)
    else
        print(io,"\n  Largest differential residual ",maximum(s.diagnostics.differential_residuals))
    end
end

function Base.show(io::IO,r::IsolatedResult)
    print(io,"Isolated system with ",r.configuration.electron_count," electrons, total energy ",r.total_energy)
    print(io," (",r.solver.status,")")
end

"""Metric expectation assuming a normalized state, or an additive occupation-weighted expectation."""
expectation(op::AbstractOperator,state::QuantumState) = braket(state,op,state)

function expectation(op::AbstractOperator,r::CalculationResult)
    r = solver_result(r)
    states,occupation = current_states(r)
    return occupation * sum(s -> expectation(op,s),states)
end

function physical_density(state,values)
    grid = get_elementgrid(state)
    return ScalarField(grid,values;unit=unit(grid)^-ndims(grid))
end

"""
    electron_density(state_or_result)

Electron number per native coordinate volume. Exact mass projects the
orbital products before summing. Restricted spatial orbitals contribute two
electrons each. States are assumed normalized in the active metric.
"""
function electron_density(s::QuantumState)
    unit(s) == NoUnits || throw(ArgumentError("electron density needs normalized state coefficients"))
    grid = get_elementgrid(s)
    values = all(!isnothing,grid.stiffness) ? real.(get_values(projected_product(s,s;conjugate_left=true))) :
                                             abs2.(get_values(s))
    return physical_density(s,values)
end

function electron_density(sd::SlaterDeterminant)
    return physical_density(first(sd),2 .* get_values(density_operator(sd)))
end

electron_density(r::RestrictedResult) = electron_density(r.occupied)
electron_density(r::EigensolveResult) = sum(electron_density,r.states)
electron_density(r::IsolatedResult) = electron_density(r.solver)

"""
    charge_density(state_or_result; charge=-1u"e_au")
    charge_density(number_density; charge=-1u"e_au")

Multiply the electron number density by the signed charge to obtain charge
per native coordinate volume.
"""
charge_density(input;kwargs...) = charge_density(electron_density(input);kwargs...)
function charge_density(density::ScalarField;charge=-1u"e_au")
    dimension(charge) == dimension(u"C") || throw(ArgumentError("charge must have electric charge units"))
    return charge*density
end
