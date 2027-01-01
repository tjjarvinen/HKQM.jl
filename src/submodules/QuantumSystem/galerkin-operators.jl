function require_lobatto(grid)
    grid isa ElementGridArray{<:Any,<:Any,<:Any,3} && all(!isnothing,grid.stiffness) ||
        throw(ArgumentError("stiffness kinetic energy requires a three-dimensional Lobatto grid"))
    return grid
end

function kinetic_scale(H, grid, energy_unit, ::Type{T}) where T
    length_unit = unit(grid) == NoUnits ? u"bohr" : unit(grid)
    return typeof(real(zero(T)))(ustrip(energy_unit*length_unit^2,kinetic_coefficient(H)))
end

function kinetic_action!(out,H,grid,src,scratch,energy_unit)
    work, permuted = scratch
    scale = kinetic_scale(H,grid,energy_unit,eltype(out))
    fill!(out,zero(eltype(out)))
    for (axis,contract!) in enumerate((contract_x!,contract_y!,contract_z!))
        matrix = grid.stiffness[axis]
        if axis == 2 && length(scratch) == 4 && device_blas(work,src,matrix)
            packed_y!(work,src,matrix,scratch[3],scratch[4])
        else
            contract!(work,src,matrix)
        end
        mass = grid.mass_matrix === :exact ? grid.mass_factors[axis] : get_weight(grid,axis)
        solve_mass_axis!(work,axis,mass,permuted)
        out .+= scale .* work
    end
    return out
end

"""
    ScalarOperator(f; unit=NoUnits, kwargs...)
    ScalarOperator(field; kwargs...)

Project multiplication by a scalar function or sampled scalar field.
Use `LocalPotential` when the multiplier is an energy.
"""
struct ScalarOperator{F,U,Q} <: AbstractOperator{1}
    potential::F
    unit::U
    quadrature::Q
    batch_size::Int
    max_workspace_bytes::Union{Nothing,Int64}
end

ScalarOperator(f; unit=NoUnits, kwargs...) = local_potential(f,unit;kwargs...)
ScalarOperator(field::ScalarField;kwargs...) = local_potential(field,unit(field);kwargs...)
ScalarOperator(grid::ElementGridArray,values::AbstractArray;unit=NoUnits,kwargs...) =
    ScalarOperator(ScalarField(grid,values;unit);kwargs...)

"""
    LocalPotential(f; unit=u"hartree", quadrature=nothing, batch_size=1,
                   max_workspace_bytes=16*1024^2)
    LocalPotential(field::ScalarField; kwargs...)

A local multiplication operator. The callable receives three stripped native
coordinates and can return a number in `unit` or a Unitful value. Resolved
atomic fields receive bohr regardless of grid units. Use a single
callable for pointwise products of functions. Multiplying two operators
composes their projected actions. A numerical field is interpolated from the
original elements. Exact projection uses per-element Gauss–Legendre quadrature
with a configurable count per axis (integer or 3-tuple). Lumped mass uses
the element's Lobatto nodes. `batch_size` controls the number of elements
handled together, and `max_workspace_bytes` limits the local workspace.
With `coordinate_unit` an ordinary callable can request a particular length unit.
"""
function LocalPotential(f;unit=u"hartree",kwargs...)
    dimension(unit) == dimension(u"hartree") ||
        throw(ArgumentError("LocalPotential requires an energy unit; use ScalarOperator for other units"))
    return local_potential(f,unit;kwargs...)
end
function LocalPotential(field::ScalarField;kwargs...)
    dimension(field) == dimension(u"hartree") || throw(ArgumentError("local potential field must carry energy units"))
    return ScalarOperator(field;kwargs...)
end

function local_potential(f, unit; quadrature=nothing, batch_size::Int=1,
                         max_workspace_bytes=16MiB, coordinate_unit=nothing)
    if !isnothing(quadrature)
        counts = quadrature isa Integer ? (quadrature,) : quadrature
        all(q -> q isa Integer && q > 0, counts) ||
            throw(ArgumentError("potential quadrature counts must be positive integers"))
        quadrature isa Integer || length(counts) == 3 ||
            throw(ArgumentError("provide one quadrature count or three axis counts"))
    end
    batch_size > 0 || throw(ArgumentError("batch_size must be positive"))
    field = isnothing(coordinate_unit) ? f : coordinate_callable(f,coordinate_unit)
    return ScalarOperator(field,unit,quadrature,batch_size,workspace_limit(max_workspace_bytes))
end

Unitful.unit(op::ScalarOperator) = op.unit
Unitful.dimension(op::ScalarOperator) = dimension(unit(op))
get_elementgrid(op::ScalarOperator) = op.potential isa ScalarField ?
    get_elementgrid(op.potential) : missing
Base.size(op::ScalarOperator) = ismissing(get_elementgrid(op)) ? missing : size(get_elementgrid(op))

struct ConjugatedPotential{F}
    field::F
end
(f::ConjugatedPotential)(x,y,z) = conj(f.field(x,y,z))
grid_potential(f::ConjugatedPotential,grid) = ConjugatedPotential(grid_potential(f.field,grid))

function Base.adjoint(op::ScalarOperator)
    f = op.potential isa ScalarField ? map(conj,op.potential) :
        ConjugatedPotential(op.potential)
    return ScalarOperator(f,unit(op),op.quadrature,op.batch_size,op.max_workspace_bytes)
end

potential_value(value, u) = value
potential_value(value::Unitful.AbstractQuantity, u) = typeof(float(ustrip(value)))(ustrip(u,value))

function quadrature_axis(axis, count)
    map(axis.elements,element_ranges(axis)) do element, inds
        T = eltype(axis)
        n = length(element)
        q = isnothing(count) ? cld(3(n-1)+1,2) : count
        q >= n || throw(ArgumentError("exact potential quadrature needs at least $n nodes per element"))
        rule = GaussLegendre(q-1,T)
        basis = element.basis
        Q = interpolation_matrix(rule.nodes,basis.nodes,basis.baryweights)
        return (; inds, Q, nodes=muladd.(rule.nodes,element.scaling,element.shift),
                 weights=rule.weights .* element.scaling)
    end
end

# One lane owns six contraction buffers. The optional quadrature field is
# needed only for a numerical potential. Views are reshaped to each element's
# dimensions, so heterogeneous element orders share the same allocation.
struct PotentialLane{V}
    z::V
    y::V
    values::V
    back_z::V
    back_y::V
    load::V
    field::V
end

struct LocalPotentialWorkspace{T,P,P2,G,A,L,V,F}
    operator::P
    bound_operator::P2
    grid::G
    axes::A
    lanes::L
    projection::V
    samples::F
    bytes::Int
    calculation_type::Type{T}
end

potential_counts(op) = op.quadrature isa Integer ? ntuple(_ -> op.quadrature,3) :
    isnothing(op.quadrature) ? (nothing,nothing,nothing) : Tuple(op.quadrature)

grid_potential(f,grid) = f

struct CoordinateCallable{F,U}
    f::F
    length_unit::U
end
function coordinate_callable(f,u)
    u isa Unitful.Units && dimension(u) == dimension(u"m") ||
        throw(ArgumentError("coordinate_unit must be a length unit"))
    f isa ScalarField && throw(ArgumentError("coordinate_unit only applies to ordinary callables"))
    return CoordinateCallable(f,u)
end
function grid_potential(f::CoordinateCallable,grid)
    unit(grid) == NoUnits && throw(ArgumentError("coordinate_unit requires a physical grid length unit"))
    scale = ustrip(f.length_unit,one(eltype(grid.weights))*unit(grid))
    return (x,y,z) -> f.f(x*scale,y*scale,z*scale)
end
static_potential(f) = false
static_potential(f::ConjugatedPotential) = static_potential(f.field)

function potential_type(op,grid)
    f = grid_potential(op.potential,grid)
    if f isa ScalarField
        check_grid(grid,get_elementgrid(f))
        return eltype(f.vals)
    end
    coords = if grid.mass_matrix === :lumped
        first.(grid.r)
    else
        map(Tuple(grid.elements),potential_counts(op)) do axis,count
            element = first(axis.elements)
            q = isnothing(count) ? cld(3(length(element)-1)+1,2) : count
            node = first(GaussLegendre(q-1,eltype(axis)).nodes)
            muladd(node,element.scaling,element.shift)
        end
    end
    return typeof(potential_value(f(coords...),unit(op)))
end

"""
    LocalPotentialWorkspace(operator, grid, source; projection=nothing)

Allocate reusable storage on the source backend. `max_workspace_bytes` bounds the interpolation
maps and lane buffers. Exact projection needs one additional full-grid buffer.
Supply a separate compatible projection buffer to share it with another operation.
"""
function LocalPotentialWorkspace(op::ScalarOperator,grid::ElementGridArray,source;
                                 projection=nothing, calculation_type=nothing)
    ndims(grid) == 3 || throw(ArgumentError("local potential application needs three axes"))
    check_backend(grid.weights,source)
    size(source) == size(grid) || throw(DimensionMismatch("potential field shape"))
    T = isnothing(calculation_type) ?
        float(promote_type(eltype(source),eltype(grid.weights),potential_type(op,grid))) :
        calculation_type
    f = grid_potential(op.potential,grid)
    bound = ScalarOperator(f,unit(op),op.quadrature,op.batch_size,op.max_workspace_bytes)
    limit = something(op.max_workspace_bytes,typemax(Int64))
    device = !on_cpu(source)
    sampled = static_potential(f) || (device && !(f isa ScalarField))
    B = sampled ? potential_type(op,grid) : Nothing
    f isa ScalarField && check_backend(source,f.vals)
    if grid.mass_matrix === :lumped
        bytes = isbitstype(B) ? length(grid)*sizeof(B) : 0
        samples = if B !== Nothing && isbitstype(B) && bytes <= limit
            sample_grid(r -> potential_value(f(r...),unit(op)),grid)
        else
            nothing
        end
        device && sampled && isnothing(samples) &&
            throw(ArgumentError("sampled potential workspace requires at least $bytes bytes"))
        return LocalPotentialWorkspace(op,bound,grid,nothing,nothing,nothing,samples,
                                       isnothing(samples) ? 0 : bytes,T)
    end
    counts = potential_counts(op)
    spatial = Tuple(grid.elements)
    sizes = map(spatial,counts) do axis,count
        map(axis.elements) do element
            n = length(element)
            q = isnothing(count) ? cld(3(n-1)+1,2) : count
            q >= n || throw(ArgumentError("exact potential quadrature needs at least $n nodes per element"))
            (n,q)
        end
    end
    n = map(ns -> maximum(first,ns), sizes)
    q = map(ns -> maximum(last,ns), sizes)
    field = op.potential isa ScalarField ? prod(q) : 0
    lengths = (n[1]*n[2]*q[3], n[1]*q[2]*q[3], prod(q),
               q[1]*q[2]*n[3], q[1]*n[2]*n[3], prod(n), field)
    lanes = min(op.batch_size,prod(length, sizes))
    metadata_bytes = sum(axis -> sum(nq -> (nq[1]+2)*nq[2],axis),sizes)*sizeof(eltype(grid.weights))
    bytes = metadata_bytes + lanes*sum(lengths)*sizeof(T)
    bytes <= limit ||
        throw(ArgumentError("potential workspace requires $bytes bytes, exceeding max_workspace_bytes"))
    rules = map(quadrature_axis,spatial,counts)
    buffers = [PotentialLane(map(l -> similar(source,T,l),lengths)...) for _ in 1:lanes]
    if isnothing(projection)
        projection = similar(source,T)
    else
        size(projection) == size(source) || throw(DimensionMismatch("projection scratch shape"))
        eltype(projection) === T || throw(ArgumentError("projection scratch element type"))
    end
    sample_bytes = isbitstype(B) ? prod(axis -> sum(last,axis),sizes)*sizeof(promote_type(B,eltype(grid.weights))) : 0
    samples = if B !== Nothing && isbitstype(B) && sample_bytes <= limit-bytes
        map(CartesianIndices(map(length,rules))) do e
            x,y,z = ntuple(i -> rules[i][e[i]],3)
            on_storage(source,[potential_value(f(xᵢ,yⱼ,zₖ),unit(op))*wx*wy*wz
             for (xᵢ,wx) in zip(x.nodes,x.weights), (yⱼ,wy) in zip(y.nodes,y.weights),
                 (zₖ,wz) in zip(z.nodes,z.weights)])
        end
    else
        nothing
    end
    device && sampled && isnothing(samples) &&
        throw(ArgumentError("sampled potential workspace requires at least $(bytes+sample_bytes) bytes"))
    device && (rules = device_rules(rules,source))
    return LocalPotentialWorkspace(op,bound,grid,rules,buffers,projection,samples,
                                   bytes+(isnothing(samples) ? 0 : sample_bytes),T)
end

weight_views((x,y,z)) = (x, reshape(y,1,:), reshape(z,1,1,:))

function device_rules(rules, prototype)
    return map(rules) do axis
        map(axis) do rule
            update = (; Q=on_storage(prototype,rule.Q), weights=on_storage(prototype,rule.weights))
            hasproperty(rule,:D) && (update = merge(update,(; D=on_storage(prototype,rule.D))))
            merge(rule,update)
        end
    end
end

local_buffer(buffer, dims...) = reshape(view(buffer,1:prod(dims)),dims)

function interpolate_element!(values, source, Q, lane)
    nx,ny,_ = size(source)
    _,qy,qz = size(values)
    z = local_buffer(lane.z,nx,ny,qz)
    y = local_buffer(lane.y,nx,qy,qz)
    contract_z!(z,source,Q[3])
    contract_y!(y,z,Q[2])
    return contract_x!(values,y,Q[1])
end

function element_load!(lane, pot, src, rules, field_transform, samples)
    Q = map(r -> r.Q,rules)
    q = map(x -> size(x,1),Q)
    n = map(x -> size(x,2),Q)
    inds = map(r -> r.inds,rules)
    weights = map(r -> r.weights,rules)
    values = local_buffer(lane.values,q...)
    interpolate_element!(values,view(src,inds...),Q,lane)
    if !isnothing(samples)
        values .*= samples
    elseif pot.potential isa ScalarField
        field = local_buffer(lane.field,q...)
        interpolate_element!(field,view(pot.potential.vals,inds...),Q,lane)
        x,y,z = weight_views(weights)
        values .*= field_transform.(field) .* x .* y .* z
    else
        x,y,z = map(r -> r.nodes,rules)
        f = pot.potential
        for k in axes(values,3), j in axes(values,2), i in axes(values,1)
            @inbounds values[i,j,k] *= potential_value(f(x[i],y[j],z[k]),unit(pot)) *
                                       weights[1][i]*weights[2][j]*weights[3][k]
        end
    end
    z = local_buffer(lane.back_z,q[1],q[2],n[3])
    y = local_buffer(lane.back_y,q[1],n[2],n[3])
    load = local_buffer(lane.load,n...)
    contract_z!(z,values,adjoint(Q[3]))
    contract_y!(y,z,adjoint(Q[2]))
    return contract_x!(load,y,adjoint(Q[1]))
end

function lumped_potential!(out,op,grid,src)
    if op.potential isa ScalarField
        out .= op.potential.vals .* src
    else
        x,y,z = grid.r
        f = op.potential
        for k in axes(out,3), j in axes(out,2), i in axes(out,1)
            @inbounds out[i,j,k] = potential_value(f(x[i],y[j],z[k]),unit(op))*src[i,j,k]
        end
    end
    return out
end

"""
    apply_potential!(out, operator, grid, source, workspace)

Apply the projected operator to numerical coefficients. Source, destination
and projection scratch must not alias. A workspace belongs to one operator
and grid, and can be reused for sequential applications.
"""
function apply_potential!(out,op::ScalarOperator,grid,src,ws::LocalPotentialWorkspace)
    ws.operator === op && ws.grid === grid ||
        throw(ArgumentError("workspace belongs to a different potential or grid"))
    size(out) == size(grid) == size(src) || throw(DimensionMismatch("potential field shape"))
    (Base.mightalias(out,src) ||
     (!isnothing(ws.projection) &&
      (Base.mightalias(out,ws.projection) || Base.mightalias(src,ws.projection)))) &&
        throw(ArgumentError("potential application requires distinct fields and projection scratch"))
    check_destination(out,ws.calculation_type)
    promote_type(ws.calculation_type,eltype(src)) === ws.calculation_type ||
        throw(ArgumentError("potential workspace cannot hold the source coefficient type"))
    if isnothing(ws.lanes)
        isnothing(ws.samples) && return lumped_potential!(out,ws.bound_operator,grid,src)
        out .= ws.samples .* src
        return out
    end
    return exact_potential!(out,ws.bound_operator,grid,src,ws)
end

function exact_potential!(out,op,grid,src,ws,field_transform=identity)
    fill!(out,zero(eltype(out)))
    elements = CartesianIndices(map(length,ws.axes))
    for start in 1:length(ws.lanes):length(elements)
        count = min(length(ws.lanes),length(elements)-start+1)
        for lane in 1:count
            i,j,k = Tuple(elements[start+lane-1])
            rules = (ws.axes[1][i],ws.axes[2][j],ws.axes[3][k])
            samples = isnothing(ws.samples) ? nothing : ws.samples[i,j,k]
            element_load!(ws.lanes[lane],op,src,rules,field_transform,samples)
        end
        # Serial scatter sums each element's contribution at shared nodes.
        for lane in 1:count
            i,j,k = Tuple(elements[start+lane-1])
            inds = (ws.axes[1][i].inds,ws.axes[2][j].inds,ws.axes[3][k].inds)
            @views out[inds...] .+= local_buffer(ws.lanes[lane].load,length.(inds)...)
        end
    end
    return project_load!(out,grid; scratch=ws.projection)
end

function (op::ScalarOperator)(qs::QuantumState)
    grid = get_elementgrid(qs)
    T = float(promote_type(eltype(qs.psi),eltype(grid.weights),potential_type(op,grid)))
    ws = LocalPotentialWorkspace(op,grid,qs.psi; calculation_type=T)
    out = similar(qs.psi,T)
    apply_potential!(out,op,grid,qs.psi,ws)
    return QuantumState(grid,out,unit(qs)*unit(op))
end

"""
    kinetic_expectation(state, kinetic=HamiltonOperatorFreeParticle())

Evaluate the discrete gradient form by differentiating each element separately
and integrating in the active transverse metric. Normalize the state first
when an energy expectation is desired.
"""
function kinetic_expectation(qs::QuantumState, H::HamiltonOperatorFreeParticle=HamiltonOperatorFreeParticle())
    grid = require_lobatto(get_elementgrid(qs))
    if !on_cpu(qs.psi)
        T = float(promote_type(eltype(qs.psi),eltype(grid.weights)))
        scratch = tensor_scratch(qs.psi,T)
        action = kinetic_action!(similar(qs.psi,T),H,grid,qs.psi,scratch,unit(H))
        return real(metric_dot(grid,qs.psi,action))*unit(qs)^2*unit(H)
    end
    T = float(promote_type(eltype(qs.psi),eltype(grid.weights)))
    axes = map(Tuple(grid.elements)) do axis
        map(axis.elements,element_ranges(axis)) do element, inds
            D = get_derivative_matrix(element)
            if grid.mass_matrix === :exact
                rule = GaussLegendre(length(element)-1,eltype(axis))
                basis = element.basis
                Q = interpolation_matrix(rule.nodes,basis.nodes,basis.baryweights)
                (; inds, Q, D=Q*D, w=rule.weights .* element.scaling)
            else
                (; inds, Q=LinearAlgebra.Diagonal(ones(eltype(axis),length(element))),
                 D, w=get_weight(element))
            end
        end
    end
    value = zero(real(zero(T)))
    for (x,y,z) in Iterators.product(axes...)
        rules = (x,y,z)
        src = view(qs.psi,x.inds,y.inds,z.inds)
        gradient = similar(qs.psi,T,size(src))
        scratch = tensor_scratch(gradient,T)
        for d in 1:3
            matrices = ntuple(i -> i == d ? rules[i].D : rules[i].Q,3)
            contract_add!(gradient,src,matrices,scratch,true,false)
            for k in eachindex(z.w), j in eachindex(y.w), i in eachindex(x.w)
                value += x.w[i]*y.w[j]*z.w[k]*abs2(gradient[i,j,k])
            end
        end
    end
    return value*kinetic_scale(H,grid,unit(H),T)*unit(qs)^2*unit(H)
end

momentum_operator(op::ScalarOperator) = momentum_operator(get_elementgrid(op))
