"""
    solve_eigen_states(H, initial_states...; max_iter=10, rtol=1e-6)

Compatibility wrapper returning the states and Ritz energies. Use
`eigensolve` for convergence status and diagnostics.
"""
function solve_eigen_states(H,states::QuantumState...;max_iter=10,rtol=1e-6)
    result = eigensolve(H,states;maxiter=max_iter,residual_tol=rtol)
    return result.states,result.energies
end

function solve_eigen_states(H,states::SlaterDeterminant;kwargs...)
    return solve_eigen_states(H,states...;kwargs...)
end

"""
Result of a block bound-state solve. Energies are in hartree and sorted.
Per-state diagnostics refer to the final canonical Ritz vectors. History
entries refer to the current orthonormal block before its next update.
"""
struct EigensolveResult{S,E,H,D}
    states::S
    energies::E
    converged::Bool
    status::Symbol
    iterations::Int
    history::H
    diagnostics::D
end

function Base.show(io::IO,result::EigensolveResult)
    print(io,"Bound-state solve (",result.status,", ",result.iterations," sweeps), ",
          length(result.states)," candidates, lowest Ritz energy ",first(result.energies))
end

function block_orthonormalize!(block,grid,metric,scratch)
    T = eltype(metric)
    R = typeof(real(zero(T)))
    threshold = 64eps(typeof(xc_primal(zero(R))))*length(block)
    coefficients = Vector{T}(undef,length(block))
    for j in eachindex(block)
        state = block[j]
        original = real(metric_dot(grid,state,state,metric,scratch))
        isfinite(original) && original > 0 || return false
        for _ in 1:2
            metric_action!(metric,grid,state,scratch)
            for i in 1:j-1
                coefficients[i] = coefficient_dot(block[i],metric)
            end
            for i in 1:j-1
                state .-= coefficients[i] .* block[i]
            end
        end
        squared = real(metric_dot(grid,state,state,metric,scratch))
        isfinite(squared) && squared > original*threshold^2 || return false
        state ./= sqrt(squared)
    end
    return true
end

"""
    orthonormalize!(states)

Reorthogonalize compatible inexact states in the active mass metric and
strip the common coefficient units as in `normalize!`. The arrays must be
distinct and of a common type. A rank-deficient block raises an error and
may be partially modified.
"""
function orthonormalize!(states)
    grid = check_initial_states(states)
    T = eltype(first(states).psi)
    all(state -> unit(state) == unit(first(states)) && eltype(state.psi) === T,states) ||
        throw(ArgumentError("in-place orthogonalization needs common units and coefficient type"))
    T === float(promote_type(T,eltype(grid.weights))) ||
        throw(ArgumentError("in-place orthogonalization needs an inexact promoted coefficient type"))
    arrays = [state.psi for state in states]
    any(Base.mightalias(arrays[i],arrays[j]) for i in eachindex(arrays) for j in 1:i-1) &&
        throw(ArgumentError("in-place orthogonalization needs distinct state arrays"))
    metric = similar(first(arrays))
    block_orthonormalize!(arrays,grid,metric,tensor_scratch(metric,T)) ||
        throw(ArgumentError("state block is rank deficient"))
    for state in states
        state.unit = NoUnits
    end
    return states
end

function check_initial_states(states)
    isempty(states) && throw(ArgumentError("provide at least one initial state"))
    all(state -> state isa QuantumState,states) ||
        throw(ArgumentError("initial states must be QuantumState values"))
    grid = get_elementgrid(first(states))
    grid isa ElementGridArray{<:Any,<:Any,<:Any,3} ||
        throw(ArgumentError("state block requires a three-dimensional element grid"))
    length(states) <= length(grid) || throw(ArgumentError("too many initial states for the grid"))
    for state in states
        check_grid(grid,get_elementgrid(state))
        dimension(state) == dimension(first(states)) ||
            throw(ArgumentError("initial states need compatible units"))
        all(isfinite,state.psi) || throw(ArgumentError("initial states must be finite"))
    end
    return grid
end

function energy_parameter(value,::Type{R}) where R
    value isa Unitful.AbstractQuantity && return R(ustrip(u"hartree",value))
    return R(value)
end

function exterior_parameter(value,R)
    isnothing(value) && return nothing
    e = energy_parameter(value,R)
    isfinite(e) || throw(ArgumentError("exterior_energy must be finite"))
    return e
end

below_exterior(e,exterior) = isnothing(exterior) || e < exterior

function energy_coefficients!(out,op,grid,src)
    state = op*QuantumState(grid,src)
    check_grid(grid,get_elementgrid(state))
    T = eltype(out)
    check_destination(out,promote_type(eltype(state.psi),T))
    scale = typeof(real(zero(T)))(ustrip(u"hartree",1*unit(state)))
    out .= scale .* state.psi
    return out
end

function potential_coefficients!(out,op::ScalarOperator,grid,src,ws)
    apply_potential!(out,op,grid,src,ws)
    scale = typeof(real(zero(eltype(out))))(ustrip(u"hartree",1*unit(op)))
    out .*= scale
    return out
end

potential_coefficients!(out,op,grid,src,ws) = energy_coefficients!(out,op,grid,src)

function one_electron_type(h,grid,prototype,V,initial_type=eltype(prototype))
    T = float(promote_type(eltype(grid.weights),initial_type,magnetic_type(h)))
    h isa LocalHamiltonian && V isa ScalarOperator &&
        return float(promote_type(T,potential_type(V,grid)))
    trial = QuantumState(grid,T.(prototype))
    action_type = h isa LocalHamiltonian ? T : eltype((h*trial).psi)
    source_type = isnothing(V) ? T : V isa ScalarOperator ? potential_type(V,grid) : eltype((V*trial).psi)
    return float(promote_type(T,action_type,source_type))
end

solver_workspace(prototype,T,h) =
    (; action=similar(prototype,T),metric=similar(prototype,T),
       tensor=tensor_scratch(prototype,T),magnetic=magnetic_workspace(h,prototype,T))

solver_potential_workspace(V,grid,work) = V isa ScalarOperator ?
    LocalPotentialWorkspace(V,grid,work.action; projection=first(work.tensor),
                            calculation_type=eltype(work.action)) : nothing

function add_magnetic_source!(out,H,grid,src,work)
    if H isa MagneticHamiltonian
        magnetic_action!(work.metric,H,grid,src,work.magnetic,first(work.tensor))
        out .+= work.metric
    end
    return out
end

function solver_action!(work,H,grid,src,V,kinetic,ws)
    if H isa LocalHamiltonian
        kinetic_action!(work.action,kinetic,grid,src,work.tensor,u"hartree")
        potential_coefficients!(work.metric,V,grid,src,ws)
        work.action .+= work.metric
        add_magnetic_source!(work.action,H,grid,src,work)
    else
        energy_coefficients!(work.action,H,grid,src)
    end
    return work.action
end

function projected_spectrum!(work,H,grid,block,V,kinetic,ws)
    n = length(block)
    projected = Matrix{eltype(work.action)}(undef,n,n)
    for j in 1:n
        action = solver_action!(work,H,grid,block[j],V,kinetic,ws)
        metric_action!(work.metric,grid,action,work.tensor)
        for i in 1:n
            projected[i,j] = coefficient_dot(block[i],work.metric)
        end
    end
    all(isfinite,projected) || return nothing
    R = typeof(real(zero(eltype(projected))))
    skew = opnorm(projected-adjoint(projected),Inf)
    scale = max(one(R),opnorm(projected,Inf))
    skew <= 128eps(R)*sqrt(R(n))*scale ||
        throw(ArgumentError("projected Hamiltonian is not Hermitian (skew $skew hartree)"))
    projected .= (projected + adjoint(projected)) ./ 2
    return projected,eigen(Hermitian(projected))
end

function rotate_block!(block,rotation, scratch=nothing)
    if !on_cpu(first(block))
        scratch = isnothing(scratch) ? similar.(block) : scratch
        for j in eachindex(block)
            fill!(scratch[j],zero(eltype(scratch[j])))
            add_block_column!(scratch[j],block,rotation,j,true)
        end
        for j in eachindex(block)
            copyto!(block[j],scratch[j])
        end
        return block
    end
    row = Vector{eltype(first(block))}(undef,length(block))
    for k in eachindex(first(block))
        for i in eachindex(block)
            row[i] = block[i][k]
        end
        for j in eachindex(block)
            block[j][k] = sum(i -> row[i]*rotation[i,j],eachindex(block))
        end
    end
    return block
end

function block_overlaps!(work,grid,left,right)
    overlap = Matrix{eltype(work.metric)}(undef,length(left),length(right))
    for j in eachindex(right)
        metric_action!(work.metric,grid,right[j],work.tensor)
        for i in eachindex(left)
            overlap[i,j] = coefficient_dot(left[i],work.metric)
        end
    end
    return overlap
end

orthogonality_error(work,grid,block) =
    LinearAlgebra.norm(block_overlaps!(work,grid,block,block) - I)

function subspace_change!(work,grid,old,new)
    S = block_overlaps!(work,grid,old,new)
    decomposition = LinearAlgebra.svd(S)
    worst = last(decomposition.S)
    R = typeof(worst)
    if worst < one(R)-sqrt(eps(R))
        return sqrt(1-worst^2)
    end
    # Form the projection residual along the least-overlapping principal
    # direction to avoid cancellation when the consecutive spaces coincide.
    v = view(decomposition.V,:,length(new))
    coefficients = S*v
    fill!(work.action,zero(eltype(work.action)))
    for i in eachindex(old,new)
        work.action .+= v[i] .* new[i] .- coefficients[i] .* old[i]
    end
    return sqrt(max(zero(R),real(metric_dot(grid,work.action,work.action,work.metric,work.tensor))))
end

function residual_norm(work,grid,field)
    return sqrt(max(zero(real(zero(eltype(field)))),
                    real(metric_dot(grid,field,field,work.metric,work.tensor))))
end

function add_block_column!(out,block,coefficients,column,scale)
    for i in eachindex(block)
        out .+= (scale*coefficients[i,column]) .* block[i]
    end
    return out
end

function residual_step!(out,work,grid,orbital,shift,a,tail,damping)
    apply_resolvent!(out,work,grid,shift,a,tail)
    out .= orbital .- damping .* out
    return out
end

function apply_resolvent!(out,work,grid,shift,a,tail)
    k = sqrt(-shift/a)
    green_load!(out,grid,work.action,k,work.tensor,tail)
    project_load!(out,grid; scratch=first(work.tensor))
    out ./= (typeof(a)(4)*typeof(a)(pi)*a)
    return out
end

function integral_image!(out,work,H,grid,block,lambda,j,V,ws,shift,a,tail)
    potential_coefficients!(work.action,V,grid,block[j],ws)
    add_magnetic_source!(work.action,H,grid,block[j],work)
    work.action .= .-work.action .- shift .* block[j]
    add_block_column!(work.action,block,lambda,j,1)
    return apply_resolvent!(out,work,grid,shift,a,tail)
end

function differential_column!(work,H,grid,block,lambda,j,V,kinetic,ws)
    solver_action!(work,H,grid,block[j],V,kinetic,ws)
    return add_block_column!(work.action,block,lambda,j,-1)
end

function effective_shifts(strategy,values,shift,shift_floor,canonical)
    strategy === :fixed && return fill(shift,length(values))
    pick(e) = e <= -shift_floor ? e : shift
    strategy === :orbital && canonical && return pick.(values)
    return fill(pick(first(values)),length(values))
end

criteria_met(tol,value) = isnothing(tol) || (!isnothing(value) && value <= tol)

function subspace_tolerance(subspace,overlap,default)
    subspace !== missing && overlap !== missing &&
        throw(ArgumentError("provide subspace_tol or the overlap_tol alias"))
    return subspace !== missing ? subspace : overlap !== missing ? overlap : default
end

"""
    eigensolve(H, initial_states; maxiter=200, energy_tol=1e-8,
               subspace_tol=1e-6, residual_tol=1e-6, rotation=:final,
               shift_strategy=:fixed, shift=-1, update=:residual, damping=1, verbosity=1)
    eigensolve(H, n; grid, initial_states=nothing, seed_width=0.2, kwargs...)

Find one candidate per initial state without mutating the inputs. In the
count form, `n` is the number of eigenstates. Pass a compatible state, state
block or prior result as `initial_states`, or omit it for generated guesses.
`damping` scales each update, and `verbosity=0` suppresses progress output.
Inspect `orbital_energies(result)`, `isconverged(result)` and
`result.diagnostics.differential_residuals` after the solve.
Use a fixed Hermitian Hamiltonian and a 3D Lobatto grid. Numeric energy
parameters are hartree. `:adaptive` uses the lowest eligible Ritz energy
for a common shift. `:orbital` uses individual eligible energies on
canonical sweeps and the common shift on other sweeps. Values above
`-shift_floor` fall back to the fixed negative shift.

Set a tolerance to `nothing` to disable it. The residual tolerance applies
to the Frobenius norm across the block of metric column norms. For
`:residual` this is the differential residual in hartree. For `:direct`
it is the dimensionless unnormalized integral residual. A direct update
requires a HamiltonOperator or a matching explicit `potential` and
`kinetic`. Secondary integral diagnostics are evaluated at
`integral_cadence` (0 disables intermediate evaluations) and at termination.
"""
function eigensolve(H::AbstractOperator{1},states;
                    maxiter::Int=200, energy_tol=1e-8, subspace_tol=missing, overlap_tol=missing, residual_tol=1e-6,
                    rotation::Symbol=:final, rotation_interval::Int=5,
                    shift_strategy::Symbol=:fixed, shift=-1, shift_floor=1e-4,
                    update::Symbol=:residual, damping=1, verbosity::Int=1, io::IO=stderr,
                    integral_cadence::Int=0, tail_correction=nothing,
                    potential=nothing, kinetic=nothing,
                    exterior_energy=H isa MagneticHamiltonian ? nothing : 0)
    start = time_ns()
    grid = require_lobatto(check_initial_states(states))
    maxiter >= 0 && rotation_interval > 0 && integral_cadence >= 0 ||
        throw(ArgumentError("invalid iteration count or cadence"))
    rotation in (:final,:each_iteration,:periodic) || throw(ArgumentError("invalid rotation strategy"))
    shift_strategy in (:fixed,:adaptive,:orbital) || throw(ArgumentError("invalid shift strategy"))
    update in (:residual,:direct) || throw(ArgumentError("invalid update strategy"))
    0 <= verbosity <= 2 || throw(ArgumentError("verbosity must be 0, 1 or 2"))
    if H isa LocalHamiltonian
        isnothing(potential) && isnothing(kinetic) ||
            throw(ArgumentError("Hamiltonian already supplies its kinetic and potential terms"))
        potential, kinetic = H.V, H.T
    end
    update === :direct && isnothing(potential) &&
        throw(ArgumentError("direct iteration requires the matching potential operator"))
    isnothing(kinetic) && (kinetic = HamiltonOperatorFreeParticle())
    kinetic isa HamiltonOperatorFreeParticle ||
        throw(ArgumentError("kinetic must be a HamiltonOperatorFreeParticle"))
    V = isnothing(potential) ? nothing : snapshot_potential(potential_operator(potential))

    initial_type = promote_type(map(s -> eltype(s.psi),states)...)
    T = one_electron_type(H,grid,first(states).psi,V,initial_type)
    T = promote_type(T,kernel_calculation_type(first(states).psi,grid.Ttensor,zero(real(zero(T)))))
    R = typeof(real(zero(T)))
    R in (Float32,Float64) ||
        throw(ArgumentError("the block eigensolver uses Float32 or Float64 small-matrix eigendecomposition"))
    μ = energy_parameter(shift,R)
    floor = energy_parameter(shift_floor,R)
    exterior = exterior_parameter(exterior_energy,R)
    η = R(damping)
    isfinite(μ) && μ < 0 && isfinite(floor) && floor > 0 ||
        throw(ArgumentError("shift must be strictly negative and shift_floor positive"))
    isfinite(η) && η > 0 || throw(ArgumentError("damping must be finite and positive"))
    etol = isnothing(energy_tol) ? nothing : energy_parameter(energy_tol,R)
    tolerance = subspace_tolerance(subspace_tol,overlap_tol,1e-6)
    stol = isnothing(tolerance) ? nothing : R(tolerance)
    rtol = isnothing(residual_tol) ? nothing :
        update === :direct ? R(residual_tol) : energy_parameter(residual_tol,R)
    all(x -> isnothing(x) || (isfinite(x) && x >= 0),(etol,stol,rtol)) ||
        throw(ArgumentError("tolerances must be finite and nonnegative"))
    a = kinetic_scale(kinetic,grid,u"hartree",T)
    isfinite(a) && a > 0 && isfinite(-μ/a) ||
        throw(ArgumentError("kinetic coefficient or preconditioner wavenumber is out of range"))
    correction = isnothing(tail_correction) ? grid.tail_correction : tail_correction
    tail = tail_factor(grid,correction,R)

    input_unit = unit(first(states))
    block = [T.(s.psi) .* R(ustrip(input_unit,one(R)*unit(s))) for s in states]
    next = similar.(block)
    prototype = first(block)
    work = solver_workspace(prototype,T,H)
    block_orthonormalize!(block,grid,work.metric,work.tensor) ||
        throw(ArgumentError("initial state block is rank deficient"))
    ws = solver_potential_workspace(V,grid,work)
    initial_orthogonality = orthogonality_error(work,grid,block)
    initial = projected_spectrum!(work,H,grid,block,V,kinetic,ws)
    isnothing(initial) && throw(ArgumentError("initial Hamiltonian action is nonfinite"))
    lambda,spectrum = initial
    iterations = 0
    history = NamedTuple[]
    applications = zeros(Int,length(block))
    energy_change = nothing
    overlap = nothing
    status = :maxiter
    while true
        sweep_start = time_ns()
        canonical = rotation === :each_iteration ||
                    (rotation === :periodic && iterations % rotation_interval == 0)
        if canonical
            rotate_block!(block,spectrum.vectors,next)
            lambda = LinearAlgebra.Diagonal(spectrum.values)
        end
        shifts = effective_shifts(shift_strategy,spectrum.values,μ,floor,canonical)
        differential = zeros(R,length(block))
        measure_integral = update === :direct ||
            (!isnothing(V) && integral_cadence > 0 && iterations % integral_cadence == 0)
        integral = measure_integral ? zeros(R,length(block)) : nothing
        advance = iterations < maxiter
        for j in eachindex(block)
            if measure_integral
                integral_image!(next[j],work,H,grid,block,lambda,j,V,ws,shifts[j],a,tail)
                applications[j] += 1
                work.action .= next[j] .- block[j]
                integral[j] = residual_norm(work,grid,work.action)
            end
            differential_column!(work,H,grid,block,lambda,j,V,kinetic,ws)
            differential[j] = residual_norm(work,grid,work.action)
            if advance && update === :residual
                residual_step!(next[j],work,grid,block[j],shifts[j],a,tail,η)
                applications[j] += 1
            elseif advance
                next[j] .= (1-η) .* block[j] .+ η .* next[j]
            end
        end
        orthogonality = orthogonality_error(work,grid,block)
        primary = LinearAlgebra.norm(update === :residual ? differential : integral)
        scale = max(one(R),maximum(abs,spectrum.values))
        energies = spectrum.values .* u"hartree"
        changes = isempty(history) ? nothing : abs.(energies - last(history).energies)
        push!(history,(; iteration=iterations, energies, changes,
            energy_change=isnothing(energy_change) ? nothing : energy_change*u"hartree", overlap,
            differential_residual=LinearAlgebra.norm(differential)*u"hartree",
            relative_residual=LinearAlgebra.norm(differential)/scale,
            differential_residuals=differential .* u"hartree", integral_residuals=integral,
            integral_residual=isnothing(integral) ? nothing : LinearAlgebra.norm(integral),
            orthogonality, shifts=shifts .* u"hartree",
            fallback=shift_strategy === :fixed ? falses(length(block)) :
                (shift_strategy === :orbital && canonical ? spectrum.values .> -floor :
                 fill(first(spectrum.values) > -floor,length(block))),
            rotation, canonical, update, shift_strategy, damping=η, helmholtz_applications=sum(applications),
            seconds=(time_ns()-sweep_start)/1e9))
        if verbosity >= 1
            println(io,"Sweep ",iterations,"  ΔE=",history[end].energy_change,
                    "  subspace=",overlap,"  residual=",primary)
        end
        verbosity == 2 && println(io,"  ",history[end])
        if !isfinite(primary) || !isfinite(orthogonality)
            status = :nonfinite
            break
        end
        if criteria_met(etol,energy_change) && criteria_met(stol,overlap) && criteria_met(rtol,primary)
            status = all(e -> below_exterior(e,exterior),spectrum.values) ? :converged : :unbound_candidates
            break
        end
        advance || break
        if !block_orthonormalize!(next,grid,work.metric,work.tensor)
            status = all(field -> all(isfinite,field),next) ? :rank_loss : :nonfinite
            break
        end
        new_spectrum = projected_spectrum!(work,H,grid,next,V,kinetic,ws)
        if isnothing(new_spectrum)
            status = :nonfinite
            break
        end
        new_lambda,new_ritz = new_spectrum
        energy_change = maximum(abs,new_ritz.values-spectrum.values)
        overlap = subspace_change!(work,grid,block,next)
        block,next = next,block
        lambda,spectrum = new_lambda,new_ritz
        iterations += 1
    end

    last_history = last(history)
    last_history.canonical || rotate_block!(block,spectrum.vectors,next)
    lambda = LinearAlgebra.Diagonal(spectrum.values)
    final_shifts = effective_shifts(shift_strategy,spectrum.values,μ,floor,true)
    differential = zeros(R,length(block))
    integral = isnothing(V) ? nothing : zeros(R,length(block))
    for j in eachindex(block)
        differential_column!(work,H,grid,block,lambda,j,V,kinetic,ws)
        differential[j] = residual_norm(work,grid,work.action)
        if !isnothing(integral)
            integral_image!(next[j],work,H,grid,block,lambda,j,V,ws,final_shifts[j],a,tail)
            applications[j] += 1
            work.action .= next[j] .- block[j]
            integral[j] = residual_norm(work,grid,work.action)
        end
    end
    final_primary = update === :direct ? integral : differential
    block_checks = criteria_met(etol,energy_change) && criteria_met(stol,overlap)
    if status === :converged && !criteria_met(rtol,LinearAlgebra.norm(final_primary))
        status = :final_residual
    end
    state_status = [!isfinite(r) ? :nonfinite : !below_exterior(e,exterior) ? :unbound_candidate :
        block_checks && criteria_met(rtol,r) ? :converged : :not_converged
        for (e,r) in zip(spectrum.values,final_primary)]
    diagnostics = (; state_status, differential_residuals=differential .* u"hartree",
        relative_residuals=differential ./ max.(one(R),abs.(spectrum.values)),
        integral_residuals=integral, initial_orthogonality,
        orthogonality=orthogonality_error(work,grid,block), final_shifts=final_shifts .* u"hartree",
        helmholtz_applications=sum(applications), applications_per_state=applications,
        seconds=(time_ns()-start)/1e9, tail_correction=correction, shift_strategy,
        restart=(; hamiltonian=snapshot_hamiltonian(H,V),kinetic,potential=V,shift=μ,damping=η,
                    tail_correction=correction,update,exterior_energy=exterior),
        state_bytes=sizeof(T)*length(grid)*length(block),
        global_scratch_bytes=sizeof(T)*length(grid)*4,
        potential_workspace_bytes=isnothing(ws) ? 0 : ws.bytes)
    verbosity >= 1 && println(io,"Bound-state solve finished after ",iterations," sweeps (",status,")")
    return EigensolveResult([QuantumState(grid,x) for x in block],spectrum.values .* u"hartree",
                            status === :converged,status,iterations,history,diagnostics)
end

eigensolve(H::AbstractOperator{1},state::QuantumState; kwargs...) =
    eigensolve(H,(state,); kwargs...)

function eigensolve(H::AbstractOperator{1},n::Integer;grid,initial_states=nothing,seed_width=0.2,kwargs...)
    1 <= n <= length(grid) || throw(ArgumentError("invalid number of eigenstates"))
    seeds = solver_seeds(grid,n,initial_states,seed_width)
    return eigensolve(H,seeds;kwargs...)
end

# Convenience entry points always use the one-electron Hamiltonian path.
HamiltonOperator(f;kwargs...) = HamiltonOperator(LocalPotential(f);kwargs...)
eigensolve(f,n::Integer;kwargs...) = eigensolve(HamiltonOperator(f),n;kwargs...)
eigensolve(f,states;kwargs...) = eigensolve(HamiltonOperator(f),states;kwargs...)
