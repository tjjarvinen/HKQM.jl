"""
Result of a fixed-iteration magnetic derivative. `last(history)` gives the
final `primal_residual` and `tangent_residual` in numerical hartree per
respective parameter scale. Use `current_response` to extract the field.
"""
struct MagneticResponse{H,S,E,D,R,U,M}
    hamiltonian::H
    states::S
    energy::E
    history::D
    reference::R
    parameter_scale::U
    metadata::M
    status::Symbol
end

response_value(x::ForwardDiff.Dual) = ForwardDiff.value(x)
response_value(x::Complex) = complex(response_value(real(x)),response_value(imag(x)))
response_tangent(x::ForwardDiff.Dual) = ForwardDiff.partials(x,1)
response_tangent(x::Complex) = complex(response_tangent(real(x)),response_tangent(imag(x)))

"""
    response_states(response; part=:tangent)

Extract independently owned numerical orbitals at the final response sweep.
Use `part=:primal` for the primal coefficients. The tangent orbitals are
derivatives per numeric parameter and are generally unnormalized.
"""
function response_states(r::MagneticResponse;part=:tangent)
    f = part === :tangent ? response_tangent :
        part === :primal ? response_value : throw(ArgumentError("unknown response part"))
    return [QuantumState(r.hamiltonian.grid,f.(s.psi)) for s in r.states]
end

function response_residuals!(images,h,V,states,work,external)
    grid = h.grid
    block = [s.psi for s in states]
    for j in eachindex(block)
        copyto!(images[j],solver_action!(work,h,grid,block[j],V,h.T,external))
    end
    lambda = block_overlaps!(work,grid,block,images)
    for j in eachindex(block)
        add_block_column!(images[j],block,lambda,j,-1)
    end
    return (; orbitals=real.(LinearAlgebra.diag(lambda)),total=sum(real,LinearAlgebra.diag(lambda)))
end

function response_residuals!(images,h,V,K,xc,plan,integration,action,hartree)
    F = make_fock(h,V,K;hartree,functional=xc,xc_plan=plan,xc_integration=integration,
                  xc_workspace=action)
    current = occupied_fock!(images,F)
    block = [s.psi for s in K.occupied]
    for j in eachindex(block)
        add_block_column!(images[j],block,current.lambda,j,-1)
    end
    return current.energy,F.xc_workspace
end

function response_residual_norm(grid,images,extract,work,metric,scratch)
    return sqrt(sum(images) do image
        work .= extract.(image)
        real(metric_dot(grid,work,work,metric,scratch))
    end)
end

"""
    magnetic_response(h, reference, A, parameter; iterations=20, shift=-1, ...)

Differentiate a fixed number of residual updates at a converged reference.
`A(x,y,z,λ)` returns the vector potential at bohr coordinates with numeric
real parameter `λ`. `reference` is a converged eigensolve, RHF or DFT result
at that same field. For DFT pass the same `functional` object/configuration
used in the reference. Reuse the reference's product/XC quadrature,
interaction scale and tail settings. The initial coefficients are constant
with respect to λ. `parameter_scale` describes the physical size of one
numeric parameter unit. Residual history uses numerical hartree units.
"""
function magnetic_response(h::HamiltonOperator,reference::Union{EigensolveResult,RHFResult,DFTResult},
                           A,parameter::Real;iterations::Int=20,shift=-1,damping=1,
                           reference_tol=1e-6,parameter_scale=1,metadata=(;),
                           charge=-1u"e_au",quadrature=nothing,functional=nothing,
                           xc_quadrature=nothing,xc_batch_size=1,product_quadrature=nothing,
                           tail_correction=nothing,interaction_scale=1,batch_size=1,
                           max_workspace_bytes=16*1024^2)
    reference.converged || throw(ArgumentError("magnetic response requires a converged reference"))
    iterations >= 0 || throw(ArgumentError("iterations must be nonnegative"))
    isfinite(parameter) && isfinite(parameter_scale) && !iszero(parameter_scale) ||
        throw(ArgumentError("invalid reference parameter or scale"))
    restricted = !(reference isa EigensolveResult)
    input,occupation = current_states(reference)
    grid = require_lobatto(check_initial_states(input))
    reference isa DFTResult && isnothing(functional) &&
        throw(ArgumentError("pass the functional used in the DFT reference"))
    !(reference isa DFTResult) && !isnothing(functional) &&
        throw(ArgumentError("an XC functional requires a DFT reference"))
    xc = isnothing(functional) ? nothing : resolve_xc(functional,grid)
    isnothing(xc) || check_dft_interaction((;interaction_scale))
    R = typeof(real(zero(eltype(first(input).psi))))
    R in (Float32,Float64) || throw(ArgumentError("response needs a Float32 or Float64 reference"))
    μ = energy_parameter(shift,R)
    η = R(damping)
    tol = energy_parameter(reference_tol,R)
    isfinite(μ) && μ < 0 && isfinite(η) && η > 0 && isfinite(tol) && tol > 0 ||
        throw(ArgumentError("require negative shift, positive damping and positive reference tolerance"))
    λ = ForwardDiff.Dual{typeof(ForwardDiff.Tag(A,R))}(R(parameter),one(R))
    potential(x,y,z) = map(v -> v + zero(λ),magnetic_vector(A(x,y,z,λ),ATOMIC_VECTOR_POTENTIAL))
    magnetic = MagneticHamiltonian(h,grid,potential;charge,quadrature)
    correction = isnothing(tail_correction) ? grid.tail_correction : tail_correction
    if restricted
        V = rhf_external(magnetic)
        K = checked_exchange(input,V,magnetic;interaction_scale,tail_correction=correction,
                             quadrature=product_quadrature,batch_size,max_workspace_bytes)
        states = K.occupied
        work = K.workspace
        external = nothing
        plan = isnothing(xc) ? nothing : xc_rules(grid,xc_quadrature;batch_size=xc_batch_size)
        integration = isnothing(plan) ? nothing : xc_integration_workspace(xc,states,grid,plan)
        hartree = similar(work.pair)
    else
        V = potential_operator(magnetic.V)
        T = one_electron_type(magnetic,grid,first(input).psi,V)
        states = [QuantumState(grid,T.(s.psi)) for s in input]
        work = solver_workspace(first(states).psi,T,magnetic)
        external = solver_potential_workspace(V,grid,work)
    end
    block = [s.psi for s in states]
    images = similar.(block)
    block_orthonormalize!(block,grid,work.metric,work.tensor) ||
        throw(ArgumentError("reference block is rank deficient"))
    a = kinetic_scale(magnetic.T,grid,HARTREE,Complex{R})
    isfinite(-μ/a) && a > 0 || throw(ArgumentError("preconditioner wavenumber is out of range"))
    tail = tail_factor(grid,correction,R)
    plain = similar(first(block),typeof(response_value(zero(eltype(first(block))))))
    metric = similar(plain)
    scratch = tensor_scratch(plain,eltype(plain))
    action = nothing
    history = NamedTuple[]
    local energy
    for sweep in 0:iterations
        if restricted
            energy,action = response_residuals!(images,magnetic,V,K,xc,plan,integration,action,hartree)
        else
            energy = response_residuals!(images,magnetic,V,states,work,external)
        end
        primal = response_residual_norm(grid,images,response_value,plain,metric,scratch)
        tangent = response_residual_norm(grid,images,response_tangent,plain,metric,scratch)
        overlap = block_overlaps!(work,grid,block,block)
        orthogonality = LinearAlgebra.norm(response_value.(overlap)-I)
        tangent_orthogonality = LinearAlgebra.norm(response_tangent.(overlap))
        all(isfinite,(primal,tangent,orthogonality,tangent_orthogonality)) ||
            throw(ArgumentError("nonfinite magnetic response on sweep $sweep"))
        sweep == 0 && primal > tol &&
            throw(ArgumentError("reference residual $primal hartree exceeds $tol at the requested field"))
        push!(history,(; sweep,primal_residual=primal,tangent_residual=tangent,
                        orthogonality,tangent_orthogonality))
        sweep == iterations && break
        for j in eachindex(block)
            copyto!(work.action,images[j])
            residual_step!(images[j],work,grid,block[j],μ,a,tail,η)
        end
        block_orthonormalize!(images,grid,work.metric,work.tensor) ||
            throw(ArgumentError("magnetic response lost occupied rank on sweep $(sweep+1)"))
        for j in eachindex(block)
            copyto!(block[j],images[j])
        end
    end
    return MagneticResponse(magnetic,states,energy,history,parameter,parameter_scale,
                            merge(metadata,(;occupation)),:fixed_iterations)
end

"""
    uniform_magnetic_response(h, reference; direction, B=(0,0,0), origin=(0,0,0), ...)

Differentiate along `B + λ*direction` at λ=0. Numeric B is in atomic units.
Direction entries are dimensionless and their magnitude is retained.
"""
function uniform_magnetic_response(h,reference;direction,B=(0,0,0),origin=(0,0,0),kwargs...)
    states,_ = current_states(reference)
    R = typeof(real(zero(eltype(first(states).psi))))
    d = R.(magnetic_vector(direction,1))
    b = R.(magnetic_vector(B,ATOMIC_MAGNETIC_FIELD))
    o = R.(magnetic_vector(origin,1u"bohr"))
    all(isfinite,d) && any(!iszero,d) || throw(ArgumentError("direction must be finite and nonzero"))
    # Split the static and tangent uniform fields once, ahead of sampling.
    base = uniform_vector_potential(b;origin=o)
    perturbation = uniform_vector_potential(d;origin=o)
    A(x,y,z,λ) = base(x,y,z) .+ λ .* perturbation(x,y,z)
    return magnetic_response(h,reference,A,zero(R);parameter_scale=ATOMIC_MAGNETIC_FIELD,
                             metadata=(;direction=d,B=b,origin=o),kwargs...)
end

"""
    cartesian_magnetic_response(h, reference; kwargs...)

Lazy ordered iterator of Bx, By and Bz response columns. Consume columns
one at a time to release their state and vector-potential storage.
"""
cartesian_magnetic_response(h,reference;kwargs...) =
    (uniform_magnetic_response(h,reference;direction=ntuple(i -> Int(i == d),3),kwargs...)
     for d in 1:3)

"""
    current_response(response; component=:total, orbital=nothing)

Extract the charge-current derivative along the response direction.
Choose the total, paramagnetic or diamagnetic part with `component` and
an index or group with `orbital`. Uniform-field response has units
equivalent to A/(m² T).
"""
function current_response(r::MagneticResponse;kwargs...)
    j = current_density(r.hamiltonian,r.states;occupation=r.metadata.occupation,kwargs...)
    meta = merge(j.metadata,r.metadata,(;kind=:response,parameter_scale=r.parameter_scale,
                                         reference_parameter=r.reference))
    return CurrentField(j.grid,map(v -> response_tangent.(v),j.components);
                        scale=j.scale/r.parameter_scale,metadata=meta)
end

"""Orbital magnetic-moment derivative from one magnetic response direction."""
magnetizability(r::MagneticResponse;origin=(0,0,0)) =
    orbital_magnetic_moment(current_response(r);origin)

"""Numerical primal energies and energy derivatives, in hartree and hartree per parameter unit."""
response_energy(r::MagneticResponse) = (;
    primal=map(x -> isnothing(x) ? nothing : response_value.(x),r.energy),
    tangent=map(x -> isnothing(x) ? nothing : response_tangent.(x),r.energy),
    parameter_scale=r.parameter_scale)

current_states(r::IsolatedResult) = current_states(r.solver)

"""
    uniform_magnetic_response(reference; direction, iterations=20,
                              origin=(0,0,0), reference_tol=1e-6, kwargs...)

Differentiate fixed residual updates along a uniform magnetic-field direction,
using the Hamiltonian and interaction settings of a converged eigensolve,
RHF, DFT or isolated-system result. A field-free reference defaults to zero
background field. For a finite-field reference use matching field and origin
settings. Numeric origins are in bohr. `shift` and `damping` default to the
reference settings and can be overridden. `reference_tol` checks the initial
primal residual in hartree.
Inspect both primal and tangent residuals in `response.history` before using
`current_response(response)`.
"""
function uniform_magnetic_response(reference::CalculationResult;direction,kwargs...)
    reference = solver_result(reference)
    reference.converged || throw(ArgumentError("magnetic response requires a converged reference"))
    settings = restart_settings(reference)
    h = settings.hamiltonian
    defaults = (;settings.shift,settings.damping,settings.tail_correction)
    if reference isa RestrictedResult
        p = settings.product_options
        defaults = merge(defaults,(;settings.interaction_scale,product_quadrature=p.quadrature,
                                  p.batch_size,p.max_workspace_bytes,settings.xc_quadrature,
                                  settings.xc_batch_size))
    end
    if h isa MagneticHamiltonian
        haskey(h.metadata,:B) || haskey(kwargs,:B) ||
            throw(ArgumentError("reference uses an arbitrary vector potential; supply its matching field explicitly or use magnetic_response"))
        defaults = merge(defaults,(; B=get(h.metadata,:B,(0,0,0)),
                         origin=get(h.metadata,:origin,(0,0,0)),h.metadata.quadrature,charge=h.charge))
        h = HamiltonOperator(h.V;m=h.T.m,output_unit=unit(h))
    end
    h isa HamiltonOperator || throw(ArgumentError("response needs a local one-electron Hamiltonian"))
    options = merge(defaults,(; kwargs...))
    if reference isa DFTResult && !haskey(options,:functional)
        xc = restore_functional(settings.xc_config)
        try
            return uniform_magnetic_response(h,reference;direction,options...,functional=xc)
        finally
            close(xc)
        end
    end
    return uniform_magnetic_response(h,reference;direction,options...)
end

cartesian_magnetic_response(reference::CalculationResult;kwargs...) =
    (uniform_magnetic_response(reference;direction=ntuple(i -> Int(i == d),3),kwargs...)
     for d in 1:3)

function current_density(reference::CalculationResult;kwargs...)
    h = restart_settings(solver_result(reference)).hamiltonian
    h isa MagneticHamiltonian || throw(ArgumentError("result has no finite-field magnetic Hamiltonian"))
    return current_density(h,reference;kwargs...)
end

function Base.show(io::IO,r::MagneticResponse)
    residual = last(r.history)
    print(io,"MagneticResponse(",residual.sweep," sweeps; primal residual ",residual.primal_residual,
          ", tangent residual ",residual.tangent_residual," hartree)")
end
function Base.show(io::IO,::MIME"text/plain",r::MagneticResponse)
    show(io,r)
    print(io,"\n  Parameter scale ",r.parameter_scale,"\n  ",r.metadata)
end
