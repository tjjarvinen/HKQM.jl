function xc_rules(grid,quadrature;batch_size::Int=1)
    batch_size > 0 || throw(ArgumentError("XC batch_size must be positive"))
    counts = potential_counts(local_potential(identity,HARTREE;quadrature))
    # With normalized native-coordinate coefficients, (native/bohr)^3
    # converts density to atomic units. D differentiates in bohr.
    scale = coulomb_scale(grid,eltype(grid.weights))
    rules = map(Tuple(grid.elements),counts) do axis,count
        map(quadrature_axis(axis,count),axis.elements) do rule,element
            merge(rule,(; D=rule.Q * get_derivative_matrix(element) .* scale))
        end
    end
    return (; rules=on_cpu(grid.weights) ? rules : device_rules(rules,grid.weights),scale,batch_size)
end

function xc_states(states,grid)
    states = states isa QuantumState ? (states,) : states
    require_lobatto(check_initial_states(states))
    check_grid(grid,get_elementgrid(first(states)))
    all(s -> unit(s) == NoUnits,states) ||
        throw(ArgumentError("XC requires numerical orbital coefficients in the native grid metric"))
    return states
end

xc_grid(s::QuantumState) = get_elementgrid(s)
function xc_grid(states)
    isempty(states) && throw(ArgumentError("provide at least one doubly occupied orbital"))
    first(states) isa QuantumState || throw(ArgumentError("XC requires QuantumState orbitals"))
    return get_elementgrid(first(states))
end

function xc_buffers(plan,prototype,::Type{T}) where T
    n = map(axis -> maximum(r -> size(r.Q,2),axis),plan.rules)
    q = map(axis -> maximum(r -> size(r.Q,1),axis),plan.rules)
    sizes = (n[1]*n[2]*q[3],n[1]*q[2]*q[3],prod(q),
             q[1]*q[2]*n[3],q[1]*n[2]*n[3],prod(n),prod(q))
    return PotentialLane(map(l -> similar(prototype,T,l),sizes)...)
end

function xc_cell(plan,index)
    rules = map(getindex,plan.rules,Tuple(index))
    Q = map(r -> r.Q,rules)
    D = ntuple(d -> Base.setindex(Q,rules[d].D,d),3)
    weights = map(r -> r.weights,rules)
    return (; Q,D,weights,inds=map(r -> r.inds,rules),q=map(length,weights))
end

function xc_cell_density!(rho,grad,states,cell,lane,scale)
    values = local_buffer(lane.values,cell.q...)
    derivatives = local_buffer(lane.field,cell.q...)
    fill!(rho,zero(eltype(rho)))
    isnothing(grad) || foreach(g -> fill!(g,zero(eltype(g))),grad)
    for s in states
        src = view(s.psi,cell.inds...)
        interpolate_element!(values,src,cell.Q,lane)
        rho .+= (2scale^3) .* abs2.(values)
        if !isnothing(grad)
            for d in 1:3
                interpolate_element!(derivatives,src,cell.D[d],lane)
                grad[d] .+= (4scale^3) .* real.(conj.(values) .* derivatives)
            end
        end
    end
    return rho
end

function xc_cell_density(states,cell,lane,scale)
    R = typeof(real(zero(eltype(lane.values))))
    rho = similar(lane.values,R,cell.q)
    grad = ntuple(_ -> similar(rho),3)
    xc_cell_density!(rho,grad,states,cell,lane,scale)
    return (; rho,gradient=grad,sigma=abs2.(grad[1]) .+ abs2.(grad[2]) .+ abs2.(grad[3]))
end

"""
    xc_density(orbitals; grid, quadrature=nothing)

Sample the doubly occupied block at element Gauss–Legendre points. Each
element record contains `rho`, Cartesian `gradient`, `sigma`, `coordinates`
(one vector per axis) and `weights` (one quadrature-weight vector per axis).
Coordinates and quantities use bohr and atomic units. Shared nodes contribute
through each incident element's local polynomial. Orbital normalization is
the caller's responsibility.
"""
function xc_density(states;grid=xc_grid(states),quadrature=nothing)
    states = xc_states(states,grid)
    plan = xc_rules(grid,quadrature)
    lane = xc_buffers(plan,first(states).psi,xc_orbital_type(grid,states))
    return map(CartesianIndices(map(length,plan.rules))) do index
        rules = map(getindex,plan.rules,Tuple(index))
        data = xc_cell_density(states,xc_cell(plan,index),lane,plan.scale)
        merge(data,(; coordinates=map(r -> r.nodes ./ plan.scale,rules),
                       weights=map(r -> r.weights ./ plan.scale,rules)))
    end
end

evaluate_xc(xc::XCFunctional,data::NamedTuple;kwargs...) =
    evaluate_xc(xc,data.rho;sigma=data.sigma,kwargs...)

xc_orbital_type(grid,states) =
    float(foldl(promote_type,(eltype(s.psi) for s in states);init=eltype(grid.weights)))

struct XCOperator{G,P,C,T} <: AbstractOperator{1}
    grid::G
    plan::P
    coefficients::C
    energy::T
end

get_elementgrid(op::XCOperator) = op.grid
Unitful.unit(::XCOperator) = HARTREE
Base.size(op::XCOperator) = size(op.grid)
Base.adjoint(op::XCOperator) = op

function xc_integration_workspace(xc,states,grid,plan)
    xc_execution_mode(xc,grid.weights)
    T = xc_orbital_type(grid,states)
    R = typeof(real(zero(T)))
    prototype = first(states).psi
    lane = xc_buffers(plan,prototype,T)
    batch_size = min(plan.batch_size,prod(length,plan.rules))
    capacity = batch_size * length(lane.values)
    rho = similar(prototype,R,capacity)
    sigma = xc.gradient ? similar(rho) : nothing
    grad = xc.gradient ? ntuple(_ -> similar(rho),3) : nothing
    weights = similar(prototype,typeof(plan.scale),capacity)
    return (; lane,batch_size,rho,sigma,grad,weights)
end

function xc_integrate(xc,states,grid,plan,::Val{operator};
                      workspace=xc_integration_workspace(xc,states,grid,plan)) where operator
    (; lane,batch_size,rho,sigma,grad,weights) = workspace
    energy = zero(eltype(rho))
    indices = CartesianIndices(map(length,plan.rules))
    cells = nothing
    ranges = Vector{UnitRange{Int}}(undef,batch_size)
    for start in 1:batch_size:length(indices)
        stop = min(start+batch_size-1,length(indices))
        offset = 0
        for n in start:stop
            cell = xc_cell(plan,indices[n])
            block = offset+1:offset+prod(cell.q)
            ranges[n-start+1] = block
            offset = last(block)
            r = reshape(view(rho,block),cell.q)
            g = isnothing(grad) ? nothing : map(a -> reshape(view(a,block),cell.q),grad)
            xc_cell_density!(r,g,states,cell,lane,plan.scale)
            if !isnothing(g)
                reshape(view(sigma,block),cell.q) .= abs2.(g[1]) .+ abs2.(g[2]) .+ abs2.(g[3])
            end
            x,y,z = weight_views(cell.weights)
            reshape(view(weights,block),cell.q) .= x .* y .* z
        end
        used = 1:offset
        w = view(weights,used)
        evaluated = evaluate_xc(xc,view(rho,used);
                               sigma=isnothing(sigma) ? nothing : view(sigma,used),
                               derivatives=0:Int(operator))
        energy += sum(w .* evaluated.energy_density) / plan.scale^3
        if operator
            for n in start:stop
                block = ranges[n-start+1]
                q = xc_cell(plan,indices[n]).q
                wb = view(weights,block)
                wv = reshape(wb .* view(evaluated.vrho,block),q)
                wg = xc.gradient ? map(grad) do g
                    reshape(2 .* wb .* view(evaluated.vsigma,block) .* view(g,block),q)
                end : nothing
                coefficient = (; wv,wg)
                isnothing(cells) && (cells = Array{typeof(coefficient)}(undef,size(indices)))
                cells[indices[n]] = coefficient
            end
        end
    end
    return operator ? XCOperator(grid,plan,cells,energy) : energy
end

"""
    xc_energy(xc, orbitals; grid, quadrature=nothing)

Integrate the semilocal XC energy in hartrees. This is a fixed-state calculation
and supports ForwardDiff through third order where Libxc supplies the required
derivatives. A hybrid's nonlocal exchange is separate.
"""
function xc_energy(xc::XCFunctional,states;grid=xc_grid(states),quadrature=nothing,batch_size=1)
    states = xc_states(states,grid)
    return xc_integrate(xc,states,grid,xc_rules(grid,quadrature;batch_size),Val(false))*HARTREE
end


"""
    xc_energy(xc; rho, weights, sigma=nothing)

Integrate supplied real density samples with a same-shaped array of
quadrature weights (bohr³ or equivalent Unitful volumes). Density and sigma
follow `evaluate_xc` conventions. This fixed-density form also accepts
ForwardDiff perturbations of the density and sigma.
"""
function xc_energy(xc::XCFunctional;rho::AbstractArray,weights::AbstractArray,sigma=nothing)
    size(weights) == size(rho) || throw(DimensionMismatch("XC weights must match the density shape"))
    w = xc_atomic.(weights,u"bohr^3")
    all(x -> x isa Real && isfinite(x),w) || throw(ArgumentError("XC weights must be finite and real"))
    e = evaluate_xc(xc,rho;sigma,derivatives=0)
    return sum(w .* e.energy_density)*HARTREE
end

"""
    xc_operator(xc, orbitals; grid, quadrature=nothing)

Freeze the matrix-free semilocal XC operator at the given occupied block.
Apply it to a compatible trial state with `op * trial`. Both metrics use the
same element Gauss–Legendre rule and their own mass solve. With (δc) an
orbital perturbation, the energy variation is four times the real active-metric
inner product of (δc) with the operator image. ForwardDiff can differentiate
the frozen-block coefficients twice where Libxc supplies third derivatives.
"""
function xc_operator(xc::XCFunctional,states;grid=xc_grid(states),quadrature=nothing,batch_size=1)
    states = xc_states(states,grid)
    return xc_integrate(xc,states,grid,xc_rules(grid,quadrature;batch_size),Val(true))
end

function xc_assemble!(out,values,matrices,inds,lane)
    qx,qy,_ = size(values)
    nx,ny,nz = map(length,inds)
    z = local_buffer(lane.back_z,qx,qy,nz)
    y = local_buffer(lane.back_y,qx,ny,nz)
    load = local_buffer(lane.load,nx,ny,nz)
    contract_z!(z,values,adjoint(matrices[3]))
    contract_y!(y,z,adjoint(matrices[2]))
    contract_x!(load,y,adjoint(matrices[1]))
    view(out,inds...) .+= load
    return out
end

function xc_action_workspace(op,prototype,T)
    lane = xc_buffers(op.plan,prototype,T)
    derivative = isnothing(first(op.coefficients).wg) ? nothing : similar(lane.values)
    return (; lane,derivative)
end

function xc_action!(out,op::XCOperator,src;scratch=nothing,
                    workspace=xc_action_workspace(op,src,eltype(out)))
    (; lane,derivative) = workspace
    fill!(out,zero(eltype(out)))
    for index in CartesianIndices(op.coefficients)
        cell = xc_cell(op.plan,index)
        wv,wg = op.coefficients[index]
        source = view(src,cell.inds...)
        values = local_buffer(lane.values,cell.q...)
        term = local_buffer(lane.field,cell.q...)
        interpolate_element!(values,source,cell.Q,lane)
        term .= wv .* values
        if !isnothing(wg)
            # Pull back D†(wg * Bc) separately, and accumulate B† terms
            # in quadrature space before a single interpolation transpose.
            for d in 1:3
                term .+= wg[d] .* interpolate_element!(
                    local_buffer(derivative,cell.q...),source,cell.D[d],lane)
            end
        end
        xc_assemble!(out,term,cell.Q,cell.inds,lane)
        if !isnothing(wg)
            for d in 1:3
                term .= wg[d] .* values
                xc_assemble!(out,term,cell.D[d],cell.inds,lane)
            end
        end
    end
    return project_load!(out,op.grid;scratch)
end

function (op::XCOperator)(trial::QuantumState)
    check_grid(op.grid,get_elementgrid(trial))
    T = promote_type(eltype(trial.psi),typeof(op.energy))
    out = xc_action!(similar(trial.psi,T),op,trial.psi)
    return QuantumState(op.grid,out,HARTREE*unit(trial))
end
