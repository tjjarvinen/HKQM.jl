# The coefficient metric integrates over native coordinate volume. A normalized
# orbital density therefore represents electrons per native coordinate volume.
function validate_occupied(states,grid)
    prototype = first(states).psi
    T = eltype(prototype)
    R = typeof(real(zero(T)))
    all(s -> unit(s) == NoUnits,states) ||
        throw(ArgumentError("occupied states must be normalized"))
    work = (; metric=similar(prototype),tensor=tensor_scratch(prototype,T))
    block = [s.psi for s in states]
    overlap = block_overlaps!(work,grid,block,block)
    LinearAlgebra.norm(overlap-I) <= 128eps(R)*length(states) ||
        throw(ArgumentError("occupied states must be orthonormal in the active metric"))
    return nothing
end

const HARTREE = u"hartree"

function product_workspace(grid,field,::Type{T},projection; kwargs...) where T
    op = LocalPotential(ScalarOperator(grid,field); kwargs...)
    return LocalPotentialWorkspace(op,grid,field; calculation_type=T,projection)
end

# Rebind only the represented coefficients. The element rules and scratch
# depend on the grid, quadrature and calculation type, never on field values.
function represented_product!(out,grid,left,right,ws,transform=identity)
    if isnothing(ws.lanes)
        out .= transform.(left) .* right
    else
        op = LocalPotential(ScalarOperator(grid,left))
        exact_potential!(out,op,grid,right,ws,transform)
    end
    return out
end

"""
    projected_product(left, right; conjugate_left=false, quadrature=nothing, ...)

Multiply two represented coefficient fields in the active metric. Exact mass
uses element-local weak projection, lumped mass uses the nodes. Returns a
QuantumState with the product unit. With `conjugate_left=true` this computes
an RHF pair density. The single-state and pair `density_operator` methods
still return pointwise sampled fields.
"""
function projected_product(left::QuantumState,right::QuantumState; conjugate_left=false,kwargs...)
    grid = require_lobatto(get_elementgrid(left))
    check_grid(grid,get_elementgrid(right))
    T = float(promote_type(eltype(grid.weights),eltype(left.psi),eltype(right.psi)))
    out = similar(left.psi,T)
    ws = product_workspace(grid,left.psi,T,nothing;kwargs...)
    represented_product!(out,grid,left.psi,right.psi,ws,conjugate_left ? conj : identity)
    return QuantumState(grid,out,unit(left)*unit(right))
end

function orbital_density!(density,pair,grid,states,product)
    fill!(density,zero(eltype(density)))
    for state in states
        represented_product!(pair,grid,state.psi,state.psi,product,conj)
        density .+= real.(pair)
    end
    return density
end

"""
    density_operator(occupied::SlaterDeterminant; quadrature=nothing, ...)

Return the projected spatial-orbital density on a Lobatto grid. The electron
number density is twice this field. `charge_density(occupied)` retains its
signed charge-per-occupied-orbital convention.
"""
function density_operator(sd::SlaterDeterminant; kwargs...)
    grid = get_elementgrid(sd)
    all(!isnothing,grid.stiffness) || return pointwise_density(sd)
    field = first(sd).psi
    T = eltype(field)
    density = similar(field,typeof(real(zero(T))))
    ws = product_workspace(grid,field,T,nothing;kwargs...)
    return ScalarOperator(grid,orbital_density!(density,similar(field),grid,sd,ws))
end

function coulomb_scale(grid,::Type{R}) where R
    unit(grid) == NoUnits && return one(R)
    return R(ustrip(unit(grid),one(R)*u"bohr"))
end

"""
    coulomb_operator(occupied; tail_correction=grid.tail_correction, ...)

Return the projected multiplier by the positive Coulomb potential of the
orbital density. The closed-shell Fock operator uses twice this multiplier.
"""
function coulomb_operator(sd::SlaterDeterminant; tail_correction=get_elementgrid(sd).tail_correction,
                          kwargs...)
    grid = get_elementgrid(sd)
    all(!isnothing,grid.stiffness) || return legacy_coulomb(sd)
    d = density_operator(sd;kwargs...)
    values = apply_poisson(grid,d.vals;tail_correction)
    values .*= coulomb_scale(grid,eltype(values))
    return LocalPotential(ScalarOperator(grid,values;unit=HARTREE);kwargs...)
end

mutable struct RHFApplications
    hartree::Int
    occupied_exchange::Int
    trial_exchange::Int
end

function rhf_workspace(grid,prototype,T,V,interaction,tail_correction,product_options,h)
    tensor = tensor_scratch(prototype,T)
    R = typeof(real(zero(T)))
    product = product_workspace(grid,prototype,T,first(tensor);product_options...)
    external = isnothing(V) ? nothing :
        LocalPotentialWorkspace(V,grid,prototype;projection=first(tensor),calculation_type=T)
    tail = tail_factor(grid,tail_correction,R)
    return (; tensor, product, external, tail, magnetic=magnetic_workspace(h,prototype,T), scale=coulomb_scale(grid,R)*interaction,
            action=similar(prototype,T), metric=similar(prototype,T),
            pair=similar(prototype,T), potential=similar(prototype,T),
            contribution=similar(prototype,T))
end

function rhf_poisson!(out,grid,source,ws)
    # Match apply_poisson's diagonal shortcut in the exact metric.
    exact = grid.mass_matrix === :exact
    green_load!(out,grid,source,nothing,ws.tensor,exact ? zero(ws.tail) : ws.tail)
    project_load!(out,grid;scratch=first(ws.tensor))
    if exact && !iszero(ws.tail)
        out .+= ws.tail .* source
    end
    out .*= ws.scale
    return out
end

struct RestrictedExchange{G,S,W,P,R} <: AbstractOperator{1}
    grid::G
    occupied::S
    workspace::W
    product_options::P
    interaction::R
    tail_correction::Bool
    applications::RHFApplications
    lock::ReentrantLock
end

struct RestrictedFock{H,V,K,A,X,R,W} <: AbstractHamiltonOperator
    h::H
    external::V
    exchange::K
    hartree::A
    xc::X
    exchange_fraction::R
    xc_workspace::W
end

get_elementgrid(K::RestrictedExchange) = K.grid
get_elementgrid(F::RestrictedFock) = get_elementgrid(F.exchange)
Base.size(op::Union{RestrictedExchange,RestrictedFock}) = size(get_elementgrid(op))
Unitful.unit(::Union{RestrictedExchange,RestrictedFock}) = HARTREE
Unitful.dimension(::RestrictedExchange) = dimension(HARTREE)
Base.adjoint(op::Union{RestrictedExchange,RestrictedFock}) = op

function rhf_type(grid,prototype,V,h)
    T = float(promote_type(eltype(grid.weights),magnetic_type(h),
                           kernel_calculation_type(prototype,grid.Ttensor,nothing),
                           isnothing(V) ? eltype(prototype) : potential_type(V,grid)))
    return promote_type(T,kernel_calculation_type(prototype,grid.Ttensor,zero(real(zero(T)))))
end

struct RealLocalPotential{F}
    field::F
end

function (f::RealLocalPotential)(x,y,z)
    value = f.field(x,y,z)
    isreal(value) || throw(ArgumentError("RHF external potential must be real"))
    return real(value)
end

grid_potential(f::RealLocalPotential,grid) = RealLocalPotential(grid_potential(f.field,grid))
static_potential(f::RealLocalPotential) = static_potential(f.field)

function rhf_external(H)
    V = potential_operator(H.V)
    V isa LocalPotential || throw(ArgumentError("RHF requires a local external potential"))
    if V.potential isa ScalarOperator
        all(isreal,V.potential.vals) || throw(ArgumentError("RHF external potential must be real"))
        # Copy numerical fields so the fixed Fock operator owns its potential.
        field = V.potential
        f = ScalarOperator(get_elementgrid(field),real.(field.vals);unit=unit(field))
    else
        f = RealLocalPotential(V.potential)
    end
    return LocalPotential(f,unit(V),V.quadrature,V.batch_size,V.max_workspace_bytes)
end

function checked_exchange(sd,V,h=nothing; interaction_scale=1, tail_correction=get_elementgrid(sd).tail_correction,
                          quadrature=nothing,batch_size=1,max_workspace_bytes=16*1024^2)
    grid = require_lobatto(check_initial_states(sd))
    validate_occupied(sd,grid)
    T = rhf_type(grid,first(sd).psi,V,h)
    R = typeof(real(zero(T)))
    scale = R(interaction_scale)
    isfinite(scale) && scale >= 0 || throw(ArgumentError("invalid interaction_scale"))
    states = [QuantumState(grid,T.(s.psi)) for s in sd]
    # Coefficients normalized in a lower precision can miss the tighter
    # invariant after promotion, even though their original metric was valid.
    scalar_type(C) = typeof(xc_primal(real(zero(C))))
    if scalar_type(eltype(first(sd).psi)) !== scalar_type(T)
        orthonormalize!(states)
    end
    product_options = (; quadrature,batch_size,max_workspace_bytes)
    ws = rhf_workspace(grid,first(states).psi,T,V,scale,tail_correction,product_options,h)
    return RestrictedExchange(grid,states,ws,product_options,scale,tail_correction,
                              RHFApplications(0,0,0),ReentrantLock())
end

"""
    exchange_operator(occupied; quadrature=nothing, ...)

Freeze a copy of the occupied block and return the positive, matrix-free
exchange operator. It accepts arbitrary trial states on the compatible grid.
"""
exchange_operator(sd::SlaterDeterminant;kwargs...) = checked_exchange(sd,nothing;kwargs...)

function exchange_operator(sd::SlaterDeterminant,i::Integer)
    all(!isnothing,get_elementgrid(sd).stiffness) || return legacy_exchange(sd,i)
    return exchange_operator(sd)*sd[i]
end

function make_fock(h,V,K; hartree=similar(K.workspace.pair),functional=nothing,xc_plan=nothing,
                   xc_integration=nothing,xc_workspace=nothing)
    ws,grid = K.workspace,K.grid
    orbital_density!(hartree,ws.pair,grid,K.occupied,ws.product)
    if iszero(K.interaction)
        fill!(hartree,zero(eltype(hartree)))
    else
        copyto!(ws.pair,hartree)
        rhf_poisson!(hartree,grid,ws.pair,ws)
        K.applications.hartree += 1
    end
    xc = if isnothing(functional)
        nothing
    else
        if isnothing(xc_integration)
            xc_integration = xc_integration_workspace(functional,K.occupied,grid,xc_plan)
        end
        xc_integrate(functional,K.occupied,grid,xc_plan,Val(true);workspace=xc_integration)
    end
    R = typeof(K.interaction)
    fraction = isnothing(functional) ? one(R) : R(functional.exact_exchange)
    if !isnothing(xc) && isnothing(xc_workspace)
        xc_workspace = xc_action_workspace(xc,ws.action,eltype(ws.action))
    end
    return RestrictedFock(h,V,K,hartree,xc,fraction,xc_workspace)
end

"""
    fock_operator(h::LocalHamiltonian, occupied; quadrature=nothing, ...)

Construct the fixed closed-shell operator `h + 2J - K`. The occupied orbitals
and numerical external potential are copied. Callable potentials must remain
static. Set `interaction_scale=0` for the noninteracting reference.
"""
function fock_operator(h::LocalHamiltonian,sd::SlaterDeterminant;kwargs...)
    V = rhf_external(h)
    return make_fock(h,V,checked_exchange(sd,V,h;kwargs...))
end

function exchange_pair!(ws,K,left,right)
    represented_product!(ws.pair,K.grid,left,right,ws.product,conj)
    return rhf_poisson!(ws.potential,K.grid,ws.pair,ws)
end

function add_exchange!(out,K,src,ws,sign)
    (iszero(K.interaction) || iszero(sign)) && return out
    for s in K.occupied
        exchange_pair!(ws,K,s.psi,src)
        K.applications.trial_exchange += 1
        represented_product!(ws.contribution,K.grid,s.psi,ws.potential,ws.product)
        out .+= sign .* ws.contribution
    end
    return out
end

function one_electron!(out,F,src,ws)
    grid = get_elementgrid(F)
    kinetic_action!(out,F.h.T,grid,src,ws.tensor,HARTREE)
    potential_coefficients!(ws.contribution,F.external,grid,src,ws.external)
    return out
end

function magnetic_fock!(out,F,src,ws)
    h = F.h
    h isa MagneticHamiltonian || return nothing
    magnetic_action!(ws.potential,h,get_elementgrid(F),src,ws.magnetic,first(ws.tensor))
    out .+= ws.potential
    return ws.potential
end

function add_local_fock!(out,F,src,ws)
    one_electron!(out,F,src,ws)
    out .+= ws.contribution
    magnetic_fock!(out,F,src,ws)
    if !iszero(F.exchange.interaction)
        represented_product!(ws.contribution,get_elementgrid(F),F.hartree,src,ws.product)
        out .+= 2 .* ws.contribution
    end
    return out
end

function fock_action!(out,F,src,ws)
    add_local_fock!(out,F,src,ws)
    add_xc!(out,F.xc,src,ws,F.xc_workspace)
    return add_exchange!(out,F.exchange,src,ws,-F.exchange_fraction)
end

add_xc!(out,::Nothing,src,ws,workspace) = out
function add_xc!(out,xc::XCOperator,src,ws,workspace)
    eltype(workspace.lane.values) === eltype(ws.contribution) ||
        (workspace = xc_action_workspace(xc,src,eltype(ws.contribution)))
    xc_action!(ws.contribution,xc,src;scratch=first(ws.tensor),workspace)
    out .+= ws.contribution
    return out
end

function operator_workspace(K,V,src,h)
    ws = K.workspace
    T = promote_type(eltype(ws.action),eltype(src))
    T === eltype(ws.action) && return ws
    return rhf_workspace(K.grid,src,T,V,K.interaction,K.tail_correction,K.product_options,h)
end

function (op::Union{RestrictedExchange,RestrictedFock})(trial::QuantumState)
    K,V = op isa RestrictedFock ? (op.exchange,op.external) : (op,nothing)
    check_grid(K.grid,get_elementgrid(trial))
    out = lock(K.lock) do
        ws = operator_workspace(K,V,trial.psi,op isa RestrictedFock ? op.h : nothing)
        out = similar(ws.action)
        if op isa RestrictedFock
            fock_action!(out,op,trial.psi,ws)
        else
            fill!(out,zero(eltype(out)))
            add_exchange!(out,K,trial.psi,ws,1)
        end
        out
    end
    return QuantumState(K.grid,out,unit(trial)*HARTREE)
end

# The inner solver owns its output buffers. Reuse the fixed operator's
# product/kernel scratch and avoid the generic QuantumState/action allocation.
function energy_coefficients!(out,F::RestrictedFock,grid,src)
    check_grid(grid,get_elementgrid(F))
    K = F.exchange
    lock(K.lock) do
        ws = operator_workspace(K,F.external,src,F.h)
        check_destination(out,eltype(ws.action))
        fock_action!(out,F,src,ws)
    end
    return out
end

function checked_real(x,scale=abs(x))
    R = typeof(xc_primal(real(x)))
    isfinite(x) || return real(x)
    abs(xc_primal(imag(x))) <= 128eps(R)*max(one(R),xc_primal(scale)) ||
        throw(ArgumentError("expected a real RHF expectation, got $x"))
    return real(x)
end

function occupied_fock!(images,F)
    K = F.exchange
    grid,ws,states = K.grid,K.workspace,K.occupied
    T = eltype(ws.action)
    kinetic = external = magnetic = exchange = zero(real(zero(T)))
    for (out,s) in zip(images,states)
        one_electron!(out,F,s.psi,ws)
        kinetic += checked_real(metric_dot(grid,s.psi,out,ws.metric,ws.tensor))
        external += checked_real(metric_dot(grid,s.psi,ws.contribution,ws.metric,ws.tensor))
        out .+= ws.contribution
        field = magnetic_fock!(out,F,s.psi,ws)
        isnothing(field) || (magnetic += checked_real(metric_dot(grid,s.psi,field,ws.metric,ws.tensor)))
        if !iszero(K.interaction)
            represented_product!(ws.contribution,grid,F.hartree,s.psi,ws.product)
            out .+= 2 .* ws.contribution
        end
        add_xc!(out,F.xc,s.psi,ws,F.xc_workspace)
    end
    # Rebuild the inexpensive density for charge and Hartree energy while
    # retaining the single cached Hartree Poisson result.
    orbital_density!(ws.action,ws.pair,grid,states,ws.product)
    hartree = 2checked_real(metric_dot(grid,ws.action,F.hartree,ws.metric,ws.tensor))
    metric_action!(ws.metric,grid,ws.action,ws.tensor)
    electrons = 2checked_real(sum(ws.metric))

    if !iszero(K.interaction) && !iszero(F.exchange_fraction)
        for j in eachindex(states), i in 1:j
            left,right = states[i].psi,states[j].psi
            exchange_pair!(ws,K,left,right)
            K.applications.occupied_exchange += 1
            pair_energy = checked_real(metric_dot(grid,ws.pair,ws.potential,ws.metric,ws.tensor))
            exchange -= (i == j ? 1 : 2)*pair_energy
            represented_product!(ws.contribution,grid,left,ws.potential,ws.product)
            images[j] .-= F.exchange_fraction .* ws.contribution
            if i != j
                represented_product!(ws.contribution,grid,ws.potential,right,ws.product,conj)
                images[i] .-= F.exchange_fraction .* ws.contribution
            end
        end
    end
    kinetic *= 2
    external *= 2
    magnetic *= 2
    semilocal = isnothing(F.xc) ? zero(kinetic) : F.xc.energy
    scaled_exchange = F.exchange_fraction*exchange
    total = kinetic+external+magnetic+hartree+semilocal+scaled_exchange
    block = [s.psi for s in states]
    lambda = block_overlaps!(ws,grid,block,images)
    energy = if isnothing(F.xc)
        trace = (kinetic+external+magnetic)/2 + checked_real(sum(diag(lambda)),opnorm(lambda,Inf))
        (; kinetic,external,hartree,exchange,total,trace)
    else
        (; kinetic,external,hartree,semilocal_xc=semilocal,
           unscaled_exchange=iszero(F.exchange_fraction) ? nothing : exchange,
           exchange=scaled_exchange,total)
    end
    F.h isa MagneticHamiltonian && (energy = merge(energy,(; magnetic)))
    return (; lambda,energy,electrons)
end

function fock_matrix(sd::SlaterDeterminant,H::LocalHamiltonian)
    F = fock_operator(H,sd)
    images = [similar(F.hartree) for _ in sd]
    return occupied_fock!(images,F).lambda .* HARTREE
end

"""
    hf_energy_components(h, occupied; kwargs...)

Evaluate the discrete electronic energy and its components as Unitful
hartree quantities, including the independent occupied-trace expression.
"""
function hf_energy_components(h::LocalHamiltonian,sd::SlaterDeterminant;kwargs...)
    F = fock_operator(h,sd;kwargs...)
    images = [similar(F.hartree) for _ in sd]
    return map(e -> e*HARTREE,occupied_fock!(images,F).energy)
end

hf_energy(sd::SlaterDeterminant,H::LocalHamiltonian;kwargs...) =
    hf_energy_components(H,sd;kwargs...).total


"""
    kohn_sham_operator(h, occupied; functional, xc_quadrature=nothing, kwargs...)

Construct the fixed restricted generalized Kohn–Sham operator for a metric-
orthonormal `SlaterDeterminant`. Hartree and exchange use the existing product
quadrature; `xc_quadrature` controls the semilocal weak operator.
"""
function kohn_sham_operator(h::LocalHamiltonian,sd::SlaterDeterminant;
                            functional,xc_quadrature=nothing,xc_batch_size=1,kwargs...)
    xc = resolve_xc(functional)
    check_dft_interaction(kwargs)
    V = rhf_external(h)
    K = checked_exchange(sd,V,h;kwargs...)
    return make_fock(h,V,K;functional=xc,xc_plan=xc_rules(K.grid,xc_quadrature;batch_size=xc_batch_size))
end

hartree_quantities(energy) = map(e -> isnothing(e) ? nothing : e*HARTREE,energy)

"""
    dft_energy_components(h, occupied; functional, xc_quadrature=nothing, kwargs...)

Evaluate fixed-block restricted DFT electronic energies in hartrees.
`semilocal_xc` is the Libxc integral, `exchange` is scaled exact exchange,
and `unscaled_exchange` is missing (`nothing`) for pure semilocal DFT.
"""
function dft_energy_components(h::LocalHamiltonian,sd::SlaterDeterminant;kwargs...)
    F = kohn_sham_operator(h,sd;kwargs...)
    images = [similar(F.hartree) for _ in sd]
    return hartree_quantities(occupied_fock!(images,F).energy)
end

resolve_xc(xc::XCFunctional) = xc
resolve_xc(identifier) = XCFunctional(identifier)

function check_dft_interaction(options)
    get(options,:interaction_scale,1) == 1 ||
        throw(ArgumentError("DFT requires the standard full-strength Coulomb interaction"))
    return nothing
end
