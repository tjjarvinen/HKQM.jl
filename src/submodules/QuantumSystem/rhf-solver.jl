"""
A closed-shell RHF approximation and its convergence diagnostics. Energies
and residuals carry hartree units. Use `status` for the termination reason
and `diagnostics.residual` for the final block residual. The `energy` named
tuple holds the electronic energy components. History entries describe the
current block before its next update. `iterations` counts accepted updates.
"""
struct RHFResult{S,E,C,H,D}
    occupied::S
    energies::E
    energy::C
    converged::Bool
    status::Symbol
    iterations::Int
    history::H
    diagnostics::D
end

"""
Restricted Kohn–Sham result with the same convergence and occupied-state
fields as `RHFResult`, semilocal and exact-exchange energies, and XC metadata.
"""
struct DFTResult{S,E,C,H,D,F}
    occupied::S
    energies::E
    energy::C
    converged::Bool
    status::Symbol
    iterations::Int
    history::H
    diagnostics::D
    functional::F
end

function Base.show(io::IO,result::DFTResult)
    print(io,"Restricted DFT (",result.status,", ",result.iterations,
          " sweeps), energy ",result.energy.total)
end

function Base.show(io::IO,result::RHFResult)
    print(io,"Restricted Hartree–Fock (",result.status,", ",result.iterations,
          " sweeps), energy ",result.energy.total)
end

function fock_symmetry(lambda)
    R = typeof(real(zero(eltype(lambda))))
    skew = opnorm(lambda-lambda',Inf)
    bound = 128eps(R)*sqrt(R(size(lambda,1)))*max(one(R),opnorm(lambda,Inf))
    skew <= bound || throw(ArgumentError("projected Fock matrix is not Hermitian (skew $skew hartree)"))
    return skew
end

function rhf_invariants(grid,ws,block,electrons)
    R = typeof(electrons)
    orthogonality = orthogonality_error(ws,grid,block)
    bound = 256eps(R)*length(block)
    ok = abs(electrons-2length(block)) <= bound && orthogonality <= bound
    return orthogonality,ok
end

function rhf_application_counts(K,helmholtz,inner_helmholtz)
    counts = K.applications
    return (; hartree=counts.hartree,occupied_exchange=counts.occupied_exchange,
            trial_exchange=counts.trial_exchange,helmholtz,inner_helmholtz)
end

"""
    rhf(h, initial_states; strategy=:orbital_residual, maxiter=200,
        energy_tol=1e-8, subspace_tol=1e-6, residual_tol=1e-6,
        shift=-1, damping=1, inner_options=(;), verbosity=1, ...)

Solve for a closed shell with two electrons per supplied spatial orbital.
The input states are copied. The outer residual is the active-metric block
norm, and overlap change is the sine of the largest occupied principal angle.
Energy parameters are in hartree. The negative `shift` sets the numerical
preconditioner, `damping` scales the update, and `verbosity=0` suppresses
progress output. A tolerance of `nothing` disables that criterion. The nested strategy forwards `inner_options` to `eigensolve`;
an inexact inner solution can be accepted with `allow_inexact_inner=true`.
`exterior_energy` is the reference for the final occupied binding check.
"""
rhf(h::LocalHamiltonian,states;kwargs...) = scf_with_states(h,states,nothing;kwargs...)

function restricted_scf(h,states,initialization,functional;strategy::Symbol=:orbital_residual,
                        maxiter::Int=200,energy_tol=1e-8,subspace_tol=missing,overlap_tol=missing,residual_tol=1e-6,
                        shift=-1,damping=1,inner_options=(;),allow_inexact_inner=false,
                        exterior_energy=h isa MagneticHamiltonian ? nothing : 0,verbosity::Int=1,io::IO=stderr,
                        xc_quadrature=nothing,xc_batch_size=1,xc_library=nothing,kwargs...)
    start = time_ns()
    method = isnothing(functional) ? "RHF" : "DFT"
    if !isnothing(functional)
        check_dft_interaction(kwargs)
        functional = resolve_xc(functional,get_elementgrid(first(states));xc_library)
    end
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative"))
    strategy in (:orbital_residual,:nested_scf) || throw(ArgumentError("unknown $method strategy"))
    0 <= verbosity <= 2 || throw(ArgumentError("verbosity must be 0, 1 or 2"))
    V = rhf_external(h)
    sd = states isa SlaterDeterminant ? states : SlaterDeterminant(collect(states))
    K = checked_exchange(sd,V,h;kwargs...)
    grid,ws = K.grid,K.workspace
    xc_plan = isnothing(functional) ? nothing : xc_rules(grid,xc_quadrature;batch_size=xc_batch_size)
    xc_integration = isnothing(xc_plan) ? nothing :
        xc_integration_workspace(functional,K.occupied,grid,xc_plan)
    xc_workspace = nothing
    R = typeof(real(zero(eltype(ws.action))))
    R in (Float32,Float64) || throw(ArgumentError("$method eigendecomposition needs Float32 or Float64"))
    μ = energy_parameter(shift,R)
    η = R(damping)
    exterior = exterior_parameter(exterior_energy,R)
    isfinite(μ) && μ < 0 && isfinite(η) && η > 0 ||
        throw(ArgumentError("require a finite negative shift, positive damping"))
    etol = isnothing(energy_tol) ? nothing : energy_parameter(energy_tol,R)
    tolerance = subspace_tolerance(subspace_tol,overlap_tol,1e-6)
    stol = isnothing(tolerance) ? nothing : R(tolerance)
    rtol = isnothing(residual_tol) ? nothing : energy_parameter(residual_tol,R)
    all(x -> isnothing(x) || (isfinite(x) && x >= 0),(etol,stol,rtol)) ||
        throw(ArgumentError("tolerances must be finite and nonnegative"))
    a = kinetic_scale(h.T,grid,HARTREE,eltype(ws.action))
    isfinite(a) && a > 0 && isfinite(-μ/a) ||
        throw(ArgumentError("kinetic coefficient or Helmholtz wavenumber is out of range"))

    inner = merge((; maxiter=200,energy_tol=nothing,
                   residual_tol=R === Float32 ? 3f-5 : 1e-7, shift,damping),inner_options,
                  (; kinetic=h.T,tail_correction=K.tail_correction,update=:residual,
                     verbosity=verbosity == 2 ? 2 : 0,io))
    inner = default_subspace_tol(inner,nothing)
    # The fixed-Fock inner solve uses the chosen exterior reference only at
    # outer termination. The Milestone 2 inner status assumes a zero exterior.
    history = NamedTuple[]
    inner_history = NamedTuple[]
    images = [similar(ws.action) for _ in K.occupied]
    hartree = similar(ws.pair)
    block = [s.psi for s in K.occupied]
    residuals = zeros(R,length(block))
    iterations = helmholtz = inner_helmholtz = 0
    delta = overlap = nothing
    status = :maxiter
    fock_seconds = inner_seconds = 0.0
    local F, current, skew, orthogonality, invariant_ok, raw_lambda
    while true
        construction = time_ns()
        F = make_fock(h,V,K;hartree,functional,xc_plan,xc_integration,xc_workspace)
        xc_workspace = F.xc_workspace
        fock_seconds += (time_ns()-construction)/1e9
        current = occupied_fock!(images,F)
        delta = isempty(history) ? nothing : abs(current.energy.total-ustrip(last(history).energy.total))
        raw_lambda = current.lambda
        finite = all(isfinite,raw_lambda) && isfinite(current.energy.total)
        skew = finite ? fock_symmetry(raw_lambda) : R(NaN)
        orthogonality,invariant_ok = rhf_invariants(grid,ws,block,current.electrons)
        for j in eachindex(block)
            add_block_column!(images[j],block,raw_lambda,j,-1)
            residuals[j] = residual_norm(ws,grid,images[j])
        end
        residual = LinearAlgebra.norm(residuals)
        push!(history,(; iteration=iterations, energy=hartree_quantities(current.energy),
            energy_change=isnothing(delta) ? nothing : delta*HARTREE, overlap,
            residual=residual*HARTREE,orthogonality,electrons=current.electrons,
            applications=rhf_application_counts(K,helmholtz,inner_helmholtz),
            seconds=(time_ns()-start)/1e9))
        verbosity >= 1 && println(io,method," sweep ",iterations,"  E=",current.energy.total,
                                   "  ΔE=",delta,"  residual=",residual)
        verbosity == 2 && println(io,"  ",last(history))
        if !finite || !isfinite(residual)
            status = :nonfinite
            break
        end
        if !invariant_ok
            status = :normalization_loss
            break
        end
        if criteria_met(etol,delta) && criteria_met(stol,overlap) && criteria_met(rtol,residual)
            status = :converged
            break
        end
        iterations == maxiter && break
        if strategy === :orbital_residual
            for j in eachindex(block)
                copyto!(ws.action,images[j])
                residual_step!(images[j],ws,grid,block[j],μ,a,ws.tail,η)
                helmholtz += 1
            end
            if !block_orthonormalize!(images,grid,ws.metric,ws.tensor)
                status = all(s -> all(isfinite,s),images) ? :rank_loss : :nonfinite_step
                break
            end
            next = images
        else
            inner_start = time_ns()
            old_calls = K.applications.trial_exchange
            solved = eigensolve(F,K.occupied;inner...)
            inner_seconds += (time_ns()-inner_start)/1e9
            d = solved.diagnostics
            inner_helmholtz += d.helmholtz_applications
            push!(inner_history,(; iteration=iterations+1,status=solved.status,
                iterations=solved.iterations,helmholtz=d.helmholtz_applications,
                exchange=K.applications.trial_exchange-old_calls,seconds=d.seconds))
            accepted = solved.converged || solved.status === :unbound_candidates ||
                       (allow_inexact_inner && solved.status in (:maxiter,:final_residual))
            if !accepted
                status = :inner_failure
                break
            end
            next = [s.psi for s in solved.states]
        end
        overlap = subspace_change!(ws,grid,block,next)
        images,block = block,next
        K = RestrictedExchange(grid,[QuantumState(grid,x) for x in block],ws,K.product_options,
                               K.interaction,K.tail_correction,K.applications,K.lock)
        iterations += 1
    end

    # At termination the block may have been used for an unsuccessful update.
    # Re-evaluate only in that case, using the still-current frozen operator.
    diagnostic_calls = 0
    if status in (:rank_loss,:nonfinite_step)
        before = K.applications.occupied_exchange
        current = occupied_fock!(images,F)
        diagnostic_calls = K.applications.occupied_exchange-before
        for j in eachindex(block)
            add_block_column!(images[j],block,current.lambda,j,-1)
        end
    end
    if status === :nonfinite
        throw(ArgumentError("$method effective Hamiltonian action or energy became nonfinite on sweep $iterations"))
    end
    spectrum = eigen(Hermitian((raw_lambda+raw_lambda')/2))
    # Rotate FΨ-ΨΛ while the original block is available. The small correction
    # gives residuals against the Hermitian Ritz matrix used for the rotation.
    correction = (raw_lambda-raw_lambda')/2
    for j in eachindex(block)
        add_block_column!(images[j],block,correction,j,1)
    end
    rotate_block!(images,spectrum.vectors)
    rotate_block!(block,spectrum.vectors)
    for j in eachindex(block)
        residuals[j] = residual_norm(ws,grid,images[j])
    end
    orthogonality,invariant_ok = rhf_invariants(grid,ws,block,current.electrons)
    if status === :converged
        if !invariant_ok || !criteria_met(rtol,LinearAlgebra.norm(residuals))
            status = :final_residual
        elseif any(e -> !below_exterior(e,exterior),spectrum.values)
            status = :unbound_candidates
        end
    end
    energy = hartree_quantities(current.energy)
    diagnostics = (; strategy,orthogonality,electrons=current.electrons,skew=skew*HARTREE,
        residuals=residuals .* HARTREE,residual=LinearAlgebra.norm(residuals)*HARTREE,
        initialization,inner_history,fock_seconds,inner_seconds,diagnostic_calls,
        restart=(; hamiltonian=snapshot_hamiltonian(h,V),shift=μ,damping=η,
                    interaction_scale=K.interaction,tail_correction=K.tail_correction,
                    K.product_options,xc_quadrature,xc_batch_size,
                    xc_config=isnothing(functional) ? nothing : functional_config(functional)),
        applications=rhf_application_counts(K,helmholtz,inner_helmholtz),
        state_bytes=sizeof(eltype(ws.action))*length(grid)*length(block),
        workspace_bytes=(6+length(ws.tensor))*sizeof(eltype(ws.action))*length(grid)+
                        ws.product.bytes+(isnothing(ws.external) ? 0 : ws.external.bytes),
        seconds=(time_ns()-start)/1e9)
    verbosity >= 1 && println(io,method," finished after ",iterations," sweeps (",status,")")
    occupied = SlaterDeterminant(K.occupied,Val(:orthonormal))
    args = (occupied,spectrum.values .* HARTREE,energy,status === :converged,
            status,iterations,history,diagnostics)
    isnothing(functional) && return RHFResult(args...)
    metadata = merge(xc_metadata(functional),(; mode=xc_execution_mode(functional,grid.weights),
                     backend=storage_type(grid.weights),mass_matrix=grid.mass_matrix,
                     xc_quadrature,calculation_type=R))
    return DFTResult(args...,metadata)
end

# Envelope times distinct tensor monomials in increasing total degree.
function rhf_initial_states(grid,n,width,::Type{T}) where T
    coordinates = grid.r
    center = map(x -> (first(x)+last(x))/2,coordinates)
    scales = map(x -> width*(last(x)-first(x)),coordinates)
    exponents = NTuple{3,Int}[]
    degree = 0
    while length(exponents) < n
        for i in degree:-1:0, j in degree-i:-1:0
            powers = (i,j,degree-i-j)
            all(powers .< size(grid)) && push!(exponents,powers)
        end
        degree += 1
    end
    return [QuantumState(grid,sample_grid(grid) do r
                xyz = (r .- center) ./ scales
                T(exp(-sum(abs2,xyz)/2)*prod(xyz .^ powers))
            end) for powers in exponents[1:n]]
end

"""
    rhf(h, n_electrons; grid, initial_states=nothing, initialization,
        seed_width=0.2, initialization_options=(;), ...)

Obtain the initial occupied block from a one-electron solve. The default
localized Gaussian envelope has width `seed_width` times the box length
on each axis and is multiplied by independent low-degree monomials.
An explicit compatible block or result starts directly by default.
Use `initialization=:noninteracting` to prepare those orbitals in the
one-electron Hamiltonian first. Initialization failures report the
one-electron solver status.
"""
rhf(h::LocalHamiltonian,n_electrons::Integer;kwargs...) =
    initialized_scf(h,n_electrons,nothing;kwargs...)

function bind_seed_grid(grid,states)
    source_grid = check_initial_states(states)
    check_grid(grid,source_grid)
    source_grid === grid && return states
    # The layout is equivalent, but the explicit grid may use different
    # Green quadrature. The solver copies these coefficients before updates.
    return [QuantumState(grid,get_values(s),unit(s)) for s in states]
end

function solver_seeds(grid,n,initial_states,seed_width)
    require_lobatto(grid)
    isfinite(seed_width) && seed_width > 0 || throw(ArgumentError("seed_width must be positive"))
    R = eltype(grid.weights)
    states = isnothing(initial_states) ? rhf_initial_states(grid,n,R(seed_width),R) :
             state_block(initial_states)
    length(states) == n || throw(ArgumentError("provide $n trial states"))
    return bind_seed_grid(grid,states)
end

default_subspace_tol(options,value) =
    haskey(options,:subspace_tol) || haskey(options,:overlap_tol) ? options :
    merge(options,(;subspace_tol=value))

function selected_seeds(initial_states,legacy)
    !isnothing(initial_states) && !isnothing(legacy) &&
        throw(ArgumentError("provide initial_states or its legacy alias"))
    return isnothing(initial_states) ? legacy : initial_states
end

function initialization_method(initialization,initial,default)
    !isnothing(initialization) && !isnothing(initial) &&
        throw(ArgumentError("provide initialization or the initial alias"))
    method = isnothing(initialization) ? something(initial,default) : initialization
    method = method === :gaussian ? :direct : method
    method in (:direct,:noninteracting) || throw(ArgumentError("unknown initialization $method"))
    return method
end

function initialized_scf(h,n_electrons,functional;grid,initialization=nothing,initial=nothing,
                         initial_states=nothing,seeds=nothing,seed_width=0.2,kwargs...)
    n_electrons > 0 && iseven(n_electrons) ||
        throw(ArgumentError("restricted SCF requires a positive even electron count"))
    n = n_electrons÷2
    n <= length(grid) || throw(ArgumentError("too many occupied orbitals for the grid"))
    input = selected_seeds(initial_states,seeds)
    guesses = solver_seeds(grid,n,input,seed_width)
    default = isnothing(input) || !isnothing(seeds) ? :noninteracting : :direct
    preparation = initialization_method(initialization,initial,default)
    return scf_with_states(h,guesses,functional;initialization=preparation,kwargs...)
end

function scf_with_states(h,input,functional;initialization=:direct,initialization_options=(;),
                         shift=-1,damping=1,verbosity::Int=1,io::IO=stderr,
                         exterior_energy=h isa MagneticHamiltonian ? nothing : 0,kwargs...)
    states = state_block(input)
    grid = check_initial_states(states)
    preparation = initialization_method(initialization,nothing,:direct)
    options = (;shift,damping,verbosity,io,exterior_energy,kwargs...)
    preparation === :direct && return restricted_scf(h,states,nothing,functional;options...)
    start = time_ns()
    V = rhf_external(h)
    initial_h = snapshot_hamiltonian(h,V)
    R = eltype(grid.weights)
    settings = default_subspace_tol(merge((; shift,damping,energy_tol=nothing,
                    residual_tol=R === Float32 ? 3f-5 : 1e-7,
                    tail_correction=get(kwargs,:tail_correction,grid.tail_correction)),
                    initialization_options,(; verbosity=verbosity == 2 ? 2 : 0,io)),nothing)
    guess = eigensolve(initial_h,states;settings...)
    bound = all(e -> below_exterior(ustrip(HARTREE,e),exterior_parameter(exterior_energy,R)),guess.energies)
    (guess.converged || guess.status === :unbound_candidates) && bound ||
        throw(ArgumentError("noninteracting initialization failed ($(guess.status))"))
    report = (; status=guess.status,iterations=guess.iterations,energies=guess.energies,
        helmholtz=guess.diagnostics.helmholtz_applications,
        diagnostic_helmholtz=guess.diagnostics.helmholtz_applications -
                            last(guess.history).helmholtz_applications,
        seconds=(time_ns()-start)/1e9)
    return restricted_scf(h,guess.states,report,functional;options...)
end

"""
    dft(h, initial_states; functional, xc_quadrature=nothing, kwargs...)
    dft(h, n_electrons; grid, functional, kwargs...)

Solve restricted LDA, GGA or global hybrid GGA using the same solver options
and bound-state conventions as `rhf`. An explicit initial block carries two
electrons per orbital. The electron-count form initializes with `eigensolve`
by default when it generates the guesses.

Supply a functional identifier such as `:b3lyp` or an `XCFunctional`.
`xc_quadrature` sets the exact-mass Gauss–Legendre node count per element
axis, and `xc_batch_size` sets how many elements are evaluated in a batch.
With device arrays, use `XCFunctional(:b3lyp; mode=:staged)` to evaluate
XC on the CPU, or supply `xc_library` with a configured device library.
"""
dft(h::LocalHamiltonian,states;functional,kwargs...) =
    scf_with_states(h,states,required_functional(functional);kwargs...)

dft(h::LocalHamiltonian,n_electrons::Integer;functional,kwargs...) =
    initialized_scf(h,n_electrons,required_functional(functional);kwargs...)

rhf(potential,states;kwargs...) = rhf(HamiltonOperator(potential),states;kwargs...)
dft(potential,states;kwargs...) = dft(HamiltonOperator(potential),states;kwargs...)

"""
    rhf_accuracy(h, occupied, left, right; kwargs...)

Measure fixed-Fock metric Hermiticity, the same-block energy trace error,
electron number, and triangular occupied-action parity. All energy errors
are in hartree and the action error is an active-metric block norm.
"""
function rhf_accuracy(h::LocalHamiltonian,sd::SlaterDeterminant,left::QuantumState,
                      right::QuantumState;kwargs...)
    F = fock_operator(h,sd;kwargs...)
    K = F.exchange
    images = [similar(F.hartree) for _ in sd]
    current = occupied_fock!(images,F)
    discrepancy = LinearAlgebra.norm([
        LinearAlgebra.norm(QuantumState(K.grid,x,HARTREE)-F*s) for (x,s) in zip(images,sd)])
    return (; hermiticity=abs(braket(left,F*right)-conj(braket(right,F*left))),
            trace_error=abs(current.energy.total-current.energy.trace)*HARTREE,
            action_error=discrepancy,electrons=current.electrons,
            skew=opnorm(current.lambda-current.lambda',Inf)*HARTREE,
            applications=rhf_application_counts(K,0,0))
end
