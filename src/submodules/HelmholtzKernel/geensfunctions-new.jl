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
        if !isnothing(bounds)
            length(bounds) >= 2 && all(isfinite,bounds) && all(x -> x > zero(x),diff(bounds)) &&
                first(bounds) >= zero(first(bounds)) && first(bounds) <= first(nodes) &&
                last(bounds) >= last(nodes) ||
                throw(ArgumentError("auxiliary bounds must be increasing and contain the nodes"))
        end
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

"""
    default_auxiliary_grid(T, length_unit=NoUnits; rule=:segmented)

The segmented 124-point rule is defined in inverse bohr for physical grids.
For dimensionless coordinates the same numerical bounds are used in native
inverse length. `:historical` reproduces the former native-coordinate rule.
"""
function default_auxiliary_grid(::Type{T}, length_unit=NoUnits; rule=:segmented) where T
    rule === :historical && return AuxiliaryGrid(T, (0,20,100,800), 32)
    rule === :segmented || throw(ArgumentError("unknown auxiliary rule $rule"))
    u = length_unit == NoUnits ? NoUnits : u"bohr^-1"
    bounds = (0, 0.125, 0.5, 2, 8, 32, 128, 512, 2048, 8192)
    counts = (20, 18, 18, 16, 12, 10, 10, 10, 10)
    return AuxiliaryGrid(T, T.(bounds) .* u, counts)
end

auxiliary_rule(q::AuxiliaryGrid) =
    AuxiliaryGrid(q.nodes,q.weights;bounds=q.bounds,counts=q.counts)
auxiliary_rule(q) = AuxiliaryGrid(collect(q) .* unit(q),get_weight(q) .* unit(q))

function convert_auxiliary(T,q::AuxiliaryGrid)
    !isnothing(q.counts) && !isnothing(q.bounds) &&
        return AuxiliaryGrid(T,q.bounds,q.counts)
    convert_values(v) = map(x -> T(ustrip(x))*unit(x),v)
    bounds = isnothing(q.bounds) ? nothing : convert_values(q.bounds)
    return AuxiliaryGrid(convert_values(q.nodes),convert_values(q.weights);bounds)
end

native_auxiliary(q, u) =
    native_auxiliary(AuxiliaryGrid(collect(q) .* unit(q), get_weight(q) .* unit(q)), u)

function native_auxiliary(q::AuxiliaryGrid, u)
    unit(first(q.nodes)) == NoUnits && unit(first(q.weights)) == NoUnits && return q
    T = typeof(ustrip(first(q.nodes)))
    convert_native(x) = T(ustrip(u^-1, x))
    bounds = isnothing(q.bounds) ? nothing : convert_native.(q.bounds)
    return AuxiliaryGrid(convert_native.(q.nodes),convert_native.(q.weights);bounds,counts=q.counts)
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

axis_mass_matrix(grid::ElementGridVectorLegendre) = Diagonal(get_weight(grid))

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

mass_factor(::ElementGridVectorLegendre, mass) = mass.diag
mass_factor(::ElementGridVectorLobatto, mass) = cholesky(mass)

function cached_axes(f, grids, args...)
    cache = IdDict()
    return map(grids, args...) do grid, extra...
        get!(cache, grid) do
            f(grid, extra...)
        end
    end
end

axis_stiffness(::ElementGridVectorLegendre) = nothing

function axis_stiffness(grid::ElementGridVectorLobatto{T}) where T
    S = zeros(T, length(grid), length(grid))
    for (element, inds) in zip(grid.elements, element_ranges(grid))
        D = get_derivative_matrix(element)
        @views S[inds,inds] .+= transpose(D) * (get_weight(element) .* D)
    end
    return Symmetric(S)
end

# The same contraction layout serves square global axes and rectangular local
# interpolation maps. Scratch shapes follow the z, y, x order of contraction.
function contract_z!(out, src, matrix)
    if !on_cpu(out) && !device_blas(out,src,matrix)
        return portable_contract!(out,src,matrix,Val(3))
    end
    mul!(reshape(out, :, size(out,3)), reshape(src, :, size(src,3)), transpose(matrix))
    return out
end

function contract_y!(out, src, matrix)
    if !on_cpu(out)
        return portable_contract!(out,src,matrix,Val(2))
    end
    for z in axes(out,3)
        @views mul!(out[:,:,z], src[:,:,z], transpose(matrix))
    end
    return out
end

function contract_x!(out, src, matrix, alpha=true, beta=false)
    if !on_cpu(out) && !(device_blas(out,src,matrix) &&
                         promote_type(eltype(out),typeof(alpha),typeof(beta)) === eltype(out))
        return portable_contract!(out,src,matrix,Val(1),alpha,beta)
    end
    mul!(reshape(out,size(out,1),:), matrix, reshape(src,size(src,1),:), alpha, beta)
    return out
end

# Scratch and destination must be mutually disjoint. The first two buffers
# have the intermediate z and y shapes. Two optional buffers pack y into
# the first dimension for a single GEMM on dense, homogeneous device data.
function contract_add!(out, src, matrices, scratch, alpha, beta)
    tmp_z, tmp_y = scratch
    contract_z!(tmp_z, src, matrices[3])
    if length(scratch) == 4 && device_blas(tmp_y,tmp_z,matrices[2])
        packed_y!(tmp_y,tmp_z,matrices[2],scratch[3],scratch[4])
    else
        contract_y!(tmp_y, tmp_z, matrices[2])
    end
    return contract_x!(out, tmp_y, matrices[1], alpha, beta)
end

tensor_scratch_count(src,T) = !on_cpu(src) && T <: LinearAlgebra.BlasFloat ? 4 : 2
tensor_scratch(src,T) = ntuple(_ -> similar(src,T),tensor_scratch_count(src,T))

function packed_y!(out,src,matrix,input_buffer,output_buffer)
    nx,ny,nz = size(src)
    oy = size(out,2)
    input = reshape(input_buffer,ny,nx,nz)
    output = reshape(output_buffer,oy,nx,nz)
    permutedims!(input,src,(2,1,3))
    mul!(reshape(output,oy,:),matrix,reshape(input,ny,:))
    permutedims!(out,output,(2,1,3))
    return out
end

uses_diagonal_mass(grid) = grid.mass_matrix === :lumped ||
    all(axis -> axis isa ElementGridVectorLegendre, grid.elements)

function metric_action!(out, grid, src, scratch)
    check_backend(grid.weights,out,src)
    if uses_diagonal_mass(grid)
        out .= grid.weights .* src
    else
        contract_add!(out, src, grid.exact_mass, scratch, true, false)
    end
    return out
end

function metric_dot(grid, left, right, out=nothing, scratch=nothing)
    if uses_diagonal_mass(grid)
        w = grid.weights
        check_backend(w,left,right)
        on_cpu(w) || return sum(conj.(left) .* w .* right)
        return mapreduce(i -> @inbounds(conj(left[i])*w[i]*right[i]), +,
                         eachindex(left,w,right))
    end
    T = promote_type(eltype(right), eltype(grid.weights))
    isnothing(out) && (out = similar(right,T))
    isnothing(scratch) && (scratch = tensor_scratch(right,T))
    return coefficient_dot(left, metric_action!(out,grid,right,scratch))
end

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

function apply_kernel!(out::AbstractArray{<:Number,3}, src::AbstractArray{<:Number,3}, kernels, k; scratch=nothing)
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

    check_backend(out,src,map(K -> K.Tmat,kernels)...)
    f = Base.mightalias(out,src) ? copy(src) : src
    load = out
    nx,ny,nz = input_size
    ox,oy,oz = output_size
    if isnothing(scratch)
        scratch = (similar(src,T,nx,ny,oz), similar(src,T,nx,oy,oz))
        if !on_cpu(src) && T <: LinearAlgebra.BlasFloat
            scratch = (scratch...,similar(src,T,ny,nx,oz),similar(src,T,oy,nx,oz))
        end
    end
    fill!(load,zero(T))
    R = typeof(real(zero(T)))
    prefactor = R(2)/sqrt(R(pi))
    for (i,t) in pairs(Tx.nodes)
        w = Tx.weights[i]
        if !isnothing(k)
            w *= iszero(t) ? (iszero(k) ? one(k) : zero(k)) : exp(-abs2((k/t)/2))
        end
        contract_add!(load, f, axis_matrices(kernels,i), scratch, prefactor*w, one(T))
    end
    return out
end

"""
    poisson_load!(out, source, Tx, Ty, Tz)

Write the positive Coulomb Galerkin load directly from three axis tensors.
This low-level method permits aliasing by copying the source when needed.
"""
poisson_load!(out,src,Tx,Ty,Tz) = apply_kernel!(out,src,(Tx,Ty,Tz),nothing)

"""
    helmholtz_load!(out, source, Tx, Ty, Tz, k)

Write the positive Yukawa Galerkin load directly from three axis tensors.
Use stripped inverse-length `k ≥ 0`. An explicit zero auxiliary node has
weight multiplier one at k=0 and zero at k>0.
"""
helmholtz_load!(out,src,Tx,Ty,Tz,k) = apply_kernel!(out,src,(Tx,Ty,Tz),k)

Base.@deprecate apply_poisson!(out,src,Tx,Ty,Tz) poisson_load!(out,src,Tx,Ty,Tz)
Base.@deprecate apply_helmholtz!(out,src,Tx,Ty,Tz,k) helmholtz_load!(out,src,Tx,Ty,Tz,k)

function solve_mass_axis!(load, axis, weights::AbstractVector, scratch=nothing)
    shape = ntuple(i -> i == axis ? length(weights) : 1, ndims(load))
    load ./= reshape(weights, shape)
    return load
end

function solve_mass_axis!(load, axis, factor, scratch=nothing)
    order = (axis, filter(!=(axis), ntuple(identity,ndims(load)))...)
    permuted = if axis == 1
        load
    elseif isnothing(scratch)
        permutedims(load,order)
    else
        permutedims!(reshape(scratch, map(i -> size(load,i), order)),load,order)
    end
    rhs = reshape(permuted,size(load,axis),:)
    solve_cholesky!(rhs,factor)
    axis == 1 || permutedims!(load,permuted,invperm(order))
    return load
end

function solve_cholesky!(rhs, factor)
    U = factor.U
    ldiv!(adjoint(U),rhs)
    ldiv!(U,rhs)
    return rhs
end

function solve_cholesky!(rhs, factor::DeviceMassFactor)
    backend = check_backend(rhs,factor.upper)
    solve_cholesky_columns!(backend)(rhs,factor.upper;ndrange=size(rhs,2))
    return rhs
end

"""
    project_load!(load, grid; mass_matrix=grid.mass_matrix)

Replace a Galerkin load with nodal coefficients. Exact Lobatto projection uses
the cached factorization built by an `ElementGridArray` with `mass_matrix=:exact`.
"""
function project_load!(load,grid::ElementGridArray; mass_matrix=grid.mass_matrix, scratch=nothing)
    check_backend(grid.weights,load)
    size(load) == size(grid) || throw(DimensionMismatch("load must match grid shape"))
    check_destination(load,promote_type(eltype(load),eltype(grid.weights)))
    if mass_matrix === :lumped || (mass_matrix === :exact &&
                                  all(g -> g isa ElementGridVectorLegendre, grid.elements))
        load ./= grid.weights
    elseif mass_matrix === :exact && grid.mass_factors !== nothing
        if !isnothing(scratch)
            length(scratch) == length(load) || throw(DimensionMismatch("mass projection scratch"))
            Base.mightalias(load,scratch) &&
                throw(ArgumentError("mass projection requires separate scratch"))
            check_backend(load,scratch)
        end
        for axis in 1:ndims(grid)
            solve_mass_axis!(load,axis,grid.mass_factors[axis],scratch)
        end
    else
        throw(ArgumentError("exact projection requires cached mass factors and mass_matrix=:exact"))
    end
    return load
end

function tail_factor(grid, tail_correction, ::Type{T}) where T
    tail_correction || return zero(T)
    isnothing(grid.auxiliary_bounds) &&
        throw(ArgumentError("tail correction requires an auxiliary cutoff"))
    return T(pi) / T(last(grid.auxiliary_bounds))^2
end

function green_load!(out, grid, src, k, scratch, tail; kernels=grid.Ttensor)
    Base.mightalias(out,src) &&
        throw(ArgumentError("grid Green application requires distinct source and destination"))
    any(a -> Base.mightalias(a,out),scratch) &&
        throw(ArgumentError("Green scratch must not alias the destination"))
    apply_kernel!(out,src,kernels,k; scratch)
    if !iszero(tail)
        contract_add!(out,src,grid.exact_mass,scratch,tail,true)
    end
    return out
end

function native_wavenumber(grid, k)
    k isa Unitful.AbstractQuantity || return k
    return typeof(float(ustrip(k)))(ustrip(unit(grid)^-1,k))
end

"""
    GreenWorkspace(grid, source; calculation_type, cache_factors=false)

Scratch for sequential Green applications on one grid. Set `calculation_type`
to the promoted type when the wavenumber or factors increase precision or
carry ForwardDiff coefficients. Create independent workspaces for concurrent
calls. The source and destination must be distinct. On device, the
experimental `cache_factors` option keeps a homogeneous copy of the axis
factors when BLAS supports the coefficient type. This can trade additional
resident storage for faster repeated complex transforms.
"""
struct GreenWorkspace{G,S,K}
    grid::G
    scratch::S
    kernels::K
end

function GreenWorkspace(grid::ElementGridArray,source::AbstractArray;
                        calculation_type=promote_type(eltype(grid.weights),
                            kernel_calculation_type(source,grid.Ttensor,nothing)),
                        cache_factors=false)
    check_backend(grid.weights,source)
    size(grid) == size(source) || throw(DimensionMismatch("source must match the grid"))
    scratch = tensor_scratch(source,calculation_type)
    kernels = grid.Ttensor
    if cache_factors && !on_cpu(source) && calculation_type <: LinearAlgebra.BlasFloat &&
       calculation_type !== eltype(first(kernels).Tmat)
        check_destination(first(scratch),eltype(first(kernels).Tmat))
        kernels = cached_axes(Tuple(grid.elements),kernels) do _, K
            KernelTensor1D(K.nodes,K.weights,calculation_type.(K.Tmat))
        end
    end
    return GreenWorkspace(grid,scratch,kernels)
end

function green_scratch(grid,src,T,workspace)
    isnothing(workspace) && return tensor_scratch(src,T)
    workspace.grid === grid && eltype(first(workspace.scratch)) === T ||
        throw(ArgumentError("Green workspace must match the grid and promoted coefficient type $T"))
    any(a -> Base.mightalias(a,src),workspace.scratch) &&
        throw(ArgumentError("Green workspace must not alias the source"))
    return workspace.scratch
end

function check_green_shape(out,grid,src)
    ndims(grid) == 3 || throw(ArgumentError("Green convolution requires a three-dimensional grid"))
    size(out) == size(grid) == size(src) ||
        throw(DimensionMismatch("source and destination must match the grid shape"))
end

function grid_green_load!(out, grid, src, k, tail_correction, workspace)
    check_green_shape(out,grid,src)
    T = promote_type(kernel_calculation_type(src,grid.Ttensor,k), eltype(grid.weights))
    check_destination(out,T)
    check_backend(grid.weights,out,src)
    scratch = green_scratch(grid,src,T,workspace)
    kernels = isnothing(workspace) ? grid.Ttensor : workspace.kernels
    return green_load!(out,grid,src,k,scratch,
                       tail_factor(grid,tail_correction,typeof(real(zero(T))));kernels)
end

"""
    poisson_load!(out, grid, source; workspace, tail_correction)
    helmholtz_load!(out, grid, source, k; workspace, tail_correction)

Assemble the weak Galerkin load for the positive Coulomb or Yukawa kernel.
Source and destination must be distinct. Use `project_load!` to recover nodal
coefficients. The leading large-t correction uses the exact mass matrix.
"""
poisson_load!(out,grid::ElementGridArray,src;tail_correction=grid.tail_correction,workspace=nothing) =
    grid_green_load!(out,grid,src,nothing,tail_correction,workspace)

helmholtz_load!(out,grid::ElementGridArray,src,k;tail_correction=grid.tail_correction,workspace=nothing) =
    grid_green_load!(out,grid,src,native_wavenumber(grid,k),tail_correction,workspace)

function apply_nodal!(out,grid,src,k,mass_matrix,tail_correction,workspace)
    check_green_shape(out,grid,src)
    R = promote_type(eltype(grid.weights),kernel_calculation_type(src,grid.Ttensor,k))
    check_destination(out,R)
    check_backend(grid.weights,out,src)
    scratch = green_scratch(grid,src,R,workspace)
    tail = tail_factor(grid,tail_correction,typeof(real(zero(R))))
    # In the exact metric the projected leading term is diagonal.
    diagonal_tail = mass_matrix === :exact || all(g -> g isa ElementGridVectorLegendre,grid.elements)
    kernels = isnothing(workspace) ? grid.Ttensor : workspace.kernels
    green_load!(out,grid,src,k,scratch,diagonal_tail ? zero(tail) : tail;kernels)
    project_load!(out,grid;mass_matrix,scratch=eltype(out) === R ? first(scratch) : similar(out))
    if diagonal_tail && !iszero(tail)
        out .+= tail .* src
    end
    return out
end

function apply_nodal(grid,src,k,mass_matrix,tail_correction,workspace)
    R = promote_type(eltype(grid.weights),kernel_calculation_type(src,grid.Ttensor,k))
    return apply_nodal!(similar(src,R,size(grid)),grid,src,k,mass_matrix,tail_correction,workspace)
end

"""
    apply_poisson(grid, source; mass_matrix=grid.mass_matrix, tail_correction, workspace)
    apply_poisson(field::ScalarField; kwargs...)
    apply_poisson!(out, grid, source; kwargs...)

Apply the positive free-space Coulomb kernel to a source on the grid, solving
`−Δu = 4π f`. Both forms return projected nodal coefficients. Output units are
source units times the square of the native length unit.
"""
apply_poisson(grid,src; mass_matrix=grid.mass_matrix, tail_correction=grid.tail_correction, workspace=nothing) =
    apply_nodal(grid,src,nothing,mass_matrix,tail_correction,workspace)

"""
    apply_poisson!(out, grid, source; kwargs...)

Write the projected result of `apply_poisson` to `out`. Source and destination
must be distinct compatible coefficient arrays.
"""
apply_poisson!(out,grid::ElementGridArray,src;
               mass_matrix=grid.mass_matrix,tail_correction=grid.tail_correction,workspace=nothing) =
    apply_nodal!(out,grid,src,nothing,mass_matrix,tail_correction,workspace)

"""
    apply_helmholtz(grid, source, k; mass_matrix=grid.mass_matrix, tail_correction, workspace)
    apply_helmholtz(field::ScalarField, k; kwargs...)
    apply_helmholtz!(out, grid, source, k; kwargs...)

Apply the positive free-space Yukawa kernel, solving `(−Δ + k²)u = 4π f`.
Both forms return projected nodal coefficients. Supply `k` in native inverse
length, or as a Unitful inverse length.
"""
apply_helmholtz(grid,src,k; mass_matrix=grid.mass_matrix, tail_correction=grid.tail_correction, workspace=nothing) =
    apply_nodal(grid,src,native_wavenumber(grid,k),mass_matrix,tail_correction,workspace)

"""
    apply_helmholtz!(out, grid, source, k; kwargs...)

Write the projected result of `apply_helmholtz` to `out`. Source and destination
must be distinct compatible coefficient arrays.
"""
apply_helmholtz!(out,grid::ElementGridArray,src,k;
                  mass_matrix=grid.mass_matrix,tail_correction=grid.tail_correction,workspace=nothing) =
    apply_nodal!(out,grid,src,native_wavenumber(grid,k),mass_matrix,tail_correction,workspace)

kernel_normalization(::Type{T}) where T = inv(4 * typeof(real(zero(T)))(pi))

"""
    solve_poisson(grid, source; kwargs...)
    solve_poisson(field::ScalarField; kwargs...)

Approximate the free-space solution of `−Δu = f` by dividing the
positive convolution by `4π`.
"""
function solve_poisson(grid,src;kwargs...)
    out = apply_poisson(grid,src;kwargs...)
    return out .*= kernel_normalization(eltype(out))
end

"""
    solve_helmholtz(grid, source, k; kwargs...)
    solve_helmholtz(field::ScalarField, k; kwargs...)

Approximate the free-space solution of `(−Δ + k²)u = f` by dividing the
positive convolution by `4π`.
Supply `k` in inverse native length or as a Unitful inverse length.
"""
function solve_helmholtz(grid,src,k;kwargs...)
    out = apply_helmholtz(grid,src,k;kwargs...)
    return out .*= kernel_normalization(eltype(out))
end

function Base.show(io::IO,workspace::GreenWorkspace)
    a = first(workspace.scratch)
    print(io,"GreenWorkspace(",join(size(workspace.grid)," × "),"; ",eltype(a),", ",
          storage_type(a),", ",length(workspace.scratch)," scratch arrays)")
end
