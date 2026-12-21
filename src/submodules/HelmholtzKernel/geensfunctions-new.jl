"""
    AuxiliaryGrid(nodes, weights)
    AuxiliaryGrid(T, bounds, nodes_per_interval)

Explicit auxiliary quadrature or a composite Gauss–Legendre rule. The last bound
is the cutoff. Supply stripped inverse-length values or use a common inverse
length unit for nodes and weights (or for all bounds).
"""
struct AuxiliaryGrid{T}
    nodes::Vector{T}
    weights::Vector{T}
    bounds::Union{Nothing,Vector{T}}
    counts::Union{Nothing,Vector{Int}}
    function AuxiliaryGrid(nodes::AbstractVector, weights::AbstractVector;
                           bounds=nothing, counts=nothing)
        isempty(nodes) && throw(ArgumentError("the auxiliary quadrature must be nonempty"))
        length(nodes) == length(weights) || throw(DimensionMismatch("auxiliary nodes and weights"))
        all(t -> isfinite(t) && t >= zero(t), nodes) ||
            throw(ArgumentError("auxiliary nodes must be finite and nonnegative"))
        issorted(nodes) && all(i -> nodes[i] < nodes[i+1], 1:length(nodes)-1) ||
            throw(ArgumentError("auxiliary nodes must be strictly increasing"))
        all(w -> isfinite(w) && w > zero(w), weights) ||
            throw(ArgumentError("auxiliary weights must be finite and positive"))
        T = promote_type(eltype(nodes), eltype(weights))
        new{T}(collect(T,nodes),collect(T,weights),
               isnothing(bounds) ? nothing : collect(T,bounds),
               isnothing(counts) ? nothing : collect(Int,counts))
    end
end

function AuxiliaryGrid(::Type{T}, bounds, counts) where {T<:AbstractFloat}
    length(bounds) >= 2 || throw(ArgumentError("at least two auxiliary bounds are required"))
    ns = counts isa Integer ? fill(counts,length(bounds)-1) : counts
    length(ns) == length(bounds)-1 && all(n -> n isa Integer && n > 0, ns) ||
        throw(ArgumentError("provide a positive node count for each auxiliary interval"))
    u = unit(first(bounds))
    b = [T(ustrip(u, x)) for x in bounds]
    first(b) >= 0 && all(isfinite,b) && all(>(0),diff(b)) ||
        throw(ArgumentError("auxiliary bounds must be finite, increasing and nonnegative"))
    intervals = [ElementGridLegendre(T, b[i], b[i+1], ns[i]) for i in eachindex(ns)]
    return AuxiliaryGrid(vcat(collect.(intervals)...) .* u,vcat(get_weight.(intervals)...) .* u;
                         bounds=b .* u,counts=ns)
end

native_auxiliary(q, u) =
    native_auxiliary(AuxiliaryGrid(collect(q) .* unit(q), get_weight(q) .* unit(q)), u)

function native_auxiliary(q::AuxiliaryGrid, u)
    unit(first(q.nodes)) == NoUnits && unit(first(q.weights)) == NoUnits && return q
    bounds = isnothing(q.bounds) ? nothing : ustrip.(u^-1,q.bounds)
    return AuxiliaryGrid(ustrip.(u^-1,q.nodes),ustrip.(u^-1,q.weights);bounds,counts=q.counts)
end

"""
    build_kernel_tensor_1d(grid, tgrid; precision=256, return_type=Float64, ntasks)

Build real Gaussian kernel coefficients for a reusable spatial axis. Auxiliary
nodes and weights retain their own precision. Construction uses scoped BigFloat
arithmetic and converts the assembled coefficients directly to `return_type`.
"""
function build_kernel_tensor_1d(grid::ElementGridVector1D, tgrid;
                                precision::Int=256, return_type::Type{<:AbstractFloat}=Float64,
                                ntasks::Int=Threads.nthreads())
    precision >= 32 || throw(ArgumentError("construction precision must be at least 32 bits"))
    ntasks >= 1 || throw(ArgumentError("ntasks must be positive"))
    native = native_auxiliary(tgrid, unit(grid))
    q = AuxiliaryGrid(native.nodes,native.weights)
    n = length(grid)
    coefficients = Array{return_type}(undef, n,n,length(q.nodes))
    groups = Dict{Int,Vector{Int}}()
    for (i,t) in pairs(q.nodes)
        bits = maximum(working_precision(a,b,t,precision) for a in grid.elements for b in grid.elements)
        push!(get!(Vector{Int},groups,bits),i)
    end
    for (bits,indices) in groups
        with_kernel_precision(bits) do
            blocks = kernel_pairs(grid,grid)
            function build!(indices)
                for i in indices
                    K = assemble_kernel(blocks,q.nodes[i],n,n,precision)
                    @views coefficients[:,:,i] .= store_kernel(return_type,K,precision)
                end
            end
            workers = min(ntasks, length(indices))
            if workers == 1
                build!(indices)
            else
                # One scope sets precision before the workers start and restores it
                # only after all of them finish. Workers never call setprecision.
                @sync for worker in 1:workers
                    Threads.@spawn build!(view(indices, worker:workers:length(indices)))
                end
            end
        end
    end
    return KernelTensor1D(q.nodes,q.weights,coefficients)
end

mass_factor(grid::ElementGridVectorLegendre) = get_weight(grid)

function axis_mass_matrix(grid::ElementGridVectorLobatto{T}) where T
    M = zeros(T,length(grid),length(grid))
    for (elem,inds) in zip(grid.elements,element_ranges(grid))
        rule = GaussLegendre(length(elem)-1,T)
        basis = elem.basis
        values = PolynomialBases.interpolation_matrix(rule.nodes,basis.nodes,basis.baryweights)
        local_mass = transpose(values) * (rule.weights .* values) .* elem.scaling
        @views M[inds,inds] .+= local_mass
    end
    return Symmetric(M)
end

mass_factor(grid::ElementGridVectorLobatto) = cholesky(axis_mass_matrix(grid))

function kernel_calculation_type(src, kernels, k)
    T = promote_type(eltype(src), map(K -> eltype(K.Tmat),kernels)...,
                     map(K -> eltype(K.weights),kernels)...)
    return isnothing(k) ? float(T) : float(promote_type(T,typeof(k),eltype(first(kernels).nodes)))
end

function check_destination(out, T)
    promote_type(eltype(out),T) === eltype(out) ||
        throw(ArgumentError("destination element type $(eltype(out)) cannot hold results of type $T"))
end

function axis_matrices(kernels, i)
    return map(K -> view(K.Tmat,:,:,i), kernels)
end

function apply_kernel!(out::AbstractArray{<:Number,3}, src::AbstractArray{<:Number,3}, kernels, k)
    Tx, Ty, Tz = kernels
    all(K -> K.nodes == Tx.nodes && K.weights == Tx.weights, kernels) ||
        throw(ArgumentError("all axes must use identical auxiliary nodes and weights"))
    input_size = map(K -> size(K.Tmat,2),kernels)
    output_size = map(K -> size(K.Tmat,1),kernels)
    size(src) == input_size && size(out) == output_size ||
        throw(DimensionMismatch("source and/or destination shape does not match the kernels"))
    isnothing(k) || (k isa Real && isfinite(k) && k >= 0) ||
        throw(ArgumentError("k must be finite, real and nonnegative"))
    T = kernel_calculation_type(src,kernels,k)
    check_destination(out,T)

    f = Base.mightalias(out,src) ? copy(src) : src
    load = eltype(out) === T ? out : similar(out,T)
    nx,ny,nz = input_size
    ox,oy,oz = output_size
    tmp_z = similar(src,T,nx,ny,oz)
    tmp_y = similar(src,T,nx,oy,oz)
    fill!(load,zero(T))
    R = typeof(real(zero(T)))
    prefactor = R(2)/sqrt(R(pi))
    for (i,t) in pairs(Tx.nodes)
        w = Tx.weights[i]
        if !isnothing(k)
            w *= iszero(t) ? (iszero(k) ? one(k) : zero(k)) : exp(-abs2((k/t)/2))
        end
        Kx,Ky,Kz = axis_matrices(kernels,i)
        mul!(reshape(tmp_z,nx*ny,oz), reshape(f,nx*ny,nz), transpose(Kz))
        for z in 1:oz
            @views mul!(tmp_y[:,:,z], tmp_z[:,:,z], transpose(Ky))
        end
        mul!(reshape(load,ox,oy*oz), Kx, reshape(tmp_y,nx,oy*oz), prefactor*w, one(T))
    end
    out === load || copyto!(out,load)
    return out
end

"""
    apply_poisson!(out, source, Tx, Ty, Tz)

Write the positive Coulomb Galerkin load in native coordinates.
"""
apply_poisson!(out,src,Tx,Ty,Tz) = apply_kernel!(out,src,(Tx,Ty,Tz),nothing)

"""
    apply_helmholtz!(out, source, Tx, Ty, Tz, k)

Write the positive Yukawa Galerkin load. Use stripped inverse-length `k ≥ 0`.
An explicit zero auxiliary node has weight multiplier one at k=0 and zero at k>0.
"""
apply_helmholtz!(out,src,Tx,Ty,Tz,k) = apply_kernel!(out,src,(Tx,Ty,Tz),k)

function solve_mass_axis!(load, axis, weights::AbstractVector)
    shape = ntuple(i -> i == axis ? length(weights) : 1, ndims(load))
    load ./= reshape(weights, shape)
    return load
end

function solve_mass_axis!(load, axis, factor)
    order = (axis, filter(!=(axis), (1,2,3))...)
    permuted = axis == 1 ? load : permutedims(load,order)
    rhs = reshape(permuted,size(load,axis),:)
    ldiv!(factor.L,rhs)
    ldiv!(factor.U,rhs)
    axis == 1 || permutedims!(load,permuted,invperm(order))
    return load
end

"""
    project_load!(load, grid; mass_matrix=grid.mass_matrix)

Replace a Galerkin load with nodal coefficients. Exact Lobatto projection uses
the cached factorization built by an `ElementGridArray` with `mass_matrix=:exact`.
"""
function project_load!(load,grid::ElementGridArray; mass_matrix=grid.mass_matrix)
    size(load) == size(grid) || throw(DimensionMismatch("load must match grid shape"))
    check_destination(load,promote_type(eltype(load),eltype(grid.weights)))
    if mass_matrix === :lumped || (mass_matrix === :exact &&
                                  all(g -> g isa ElementGridVectorLegendre, grid.elements))
        load ./= grid.weights
    elseif mass_matrix === :exact && grid.mass_factors !== nothing
        for axis in 1:3
            solve_mass_axis!(load,axis,grid.mass_factors[axis])
        end
    else
        throw(ArgumentError("exact projection requires cached mass factors and mass_matrix=:exact"))
    end
    return load
end

function apply_nodal(grid::ElementGridArray{T,<:Any,<:Any,3},src,k,mass_matrix) where T
    R = promote_type(T,kernel_calculation_type(src,grid.Ttensor,k))
    out = similar(src,R,size(grid))
    apply_kernel!(out,src,grid.Ttensor,k)
    return project_load!(out,grid; mass_matrix)
end

"""
    apply_poisson(grid, source; mass_matrix=grid.mass_matrix)

Apply the positive Coulomb kernel and return nodal values. Output units are
source units times the square of the native length unit.
"""
apply_poisson(grid,src; mass_matrix=grid.mass_matrix) = apply_nodal(grid,src,nothing,mass_matrix)

"""
    apply_helmholtz(grid, source, k; mass_matrix=grid.mass_matrix)

Apply the positive Yukawa kernel and return nodal values. Supply `k` in native
inverse length, or as a Unitful inverse length.
"""
function apply_helmholtz(grid,src,k; mass_matrix=grid.mass_matrix)
    k_native = k isa Unitful.AbstractQuantity ? ustrip(unit(grid)^-1,k) : k
    return apply_nodal(grid,src,k_native,mass_matrix)
end
