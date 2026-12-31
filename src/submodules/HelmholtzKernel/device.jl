# Coordinates and quadrature descriptions stay on the host. Numerical fields
# use the storage of the grid weights or of an explicitly supplied prototype.
on_cpu(a) = get_backend(a) isa CPU

storage_parent(a) = a
storage_parent(a::Union{SubArray,Base.ReshapedArray,Adjoint,Transpose,Symmetric}) =
    storage_parent(parent(a))

function check_backend(reference, arrays...)
    backend = get_backend(reference)
    all(a -> get_backend(a) == backend, arrays) ||
        throw(ArgumentError("numerical arrays must use the same execution backend"))
    if !on_cpu(reference) && isdefined(KernelAbstractions,:device)
        device = KernelAbstractions.device
        primary = storage_parent(reference)
        if applicable(device,backend,primary)
            expected = device(backend,primary)
            all(a -> device(backend,storage_parent(a)) == expected,arrays) ||
                throw(ArgumentError("numerical arrays must reside on the same device"))
        end
    end
    return backend
end

function on_storage(reference, host::Array)
    on_cpu(reference) && return host
    out = similar(reference, eltype(host), size(host))
    copyto!(out, host)
    return out
end

store_axis(_, ::Nothing) = nothing
store_axis(storage, matrix) = storage(Matrix(matrix))

struct DeviceMassFactor{A}
    upper::A
end

# Forward/back substitution per independent column. This also handles right
# hand sides with complex or ForwardDiff coefficients and real mass factors.
@kernel function solve_cholesky_columns!(rhs, upper)
    column = @index(Global, Linear)
    n = size(upper, 1)
    @inbounds for i in 1:n
        value = rhs[i,column]
        for j in 1:i-1
            value -= conj(upper[j,i])*rhs[j,column]
        end
        rhs[i,column] = value/conj(upper[i,i])
    end
    @inbounds for i in n:-1:1
        value = rhs[i,column]
        for j in i+1:n
            value -= upper[i,j]*rhs[j,column]
        end
        rhs[i,column] = value/upper[i,i]
    end
end

# Scalar arithmetic for types unsupported by device BLAS and for strided
# element views. A work item owns exactly one output coefficient.
@kernel function contract_coefficients!(out, source, matrix, ::Val{axis}, alpha, beta) where axis
    i,j,k = @index(Global, NTuple)
    index = (i,j,k)
    value = zero(eltype(out))
    @inbounds for l in axes(matrix,2)
        value += matrix[index[axis],l]*source[Base.setindex(index,l,axis)...]
    end
    @inbounds out[i,j,k] = iszero(beta) ? alpha*value : alpha*value + beta*out[i,j,k]
end

function portable_contract!(out,source,matrix,axis::Val{d},alpha=true,beta=false) where d
    size(matrix,2) == size(source,d) &&
        size(out) == Base.setindex(size(source),size(matrix,1),d) ||
        throw(DimensionMismatch("axis contraction shapes do not match"))
    Base.mightalias(out,source) &&
        throw(ArgumentError("axis contraction needs distinct input and output buffers"))
    backend = check_backend(out,source,matrix)
    contract_coefficients!(backend)(out,source,matrix,axis,alpha,beta;ndrange=size(out))
    return out
end

device_blas(out, source, matrix) =
    eltype(out) <: LinearAlgebra.BlasFloat && eltype(out) === eltype(source) === eltype(matrix) &&
    !(out isa SubArray || source isa SubArray)

# Device dot products also accept element types unsupported by vendor BLAS.
function coefficient_dot(left,right)
    on_cpu(left) || return sum(conj.(left) .* right)
    T = promote_type(eltype(left),eltype(right))
    if T <: Union{Float32,ComplexF32}
        A = T === Float32 ? Float64 : ComplexF64
        value = sum(i -> @inbounds(conj(A(left[i]))*A(right[i])),eachindex(left,right))
        return T(value)
    end
    return dot(left,right)
end
