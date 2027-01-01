

"""
    QuantumState(grid, coefficients[, unit])
    QuantumState(grid, f; unit=NoUnits)
    QuantumState(grid, state::QuantumState)

Represent an orbital by nodal coefficients. The array constructor keeps
the supplied array. The callable receives stripped coordinates in the
grid's native length unit and is sampled on the grid. The last form
copies an existing state to an equivalent basis, with optional storage
or precision conversion. Use `normalize!` to normalize in the active metric.
"""
mutable struct QuantumState{TA,T,N}
    elementgrid::AbstractElementGrid
    psi::TA
    unit::Unitful.FreeUnits
    function QuantumState(aeg::AbstractElementGrid, ψ::AbstractArray{T,N}, unit::Unitful.FreeUnits=NoUnits) where {T,N}
        size(aeg) == size(ψ) || throw(DimensionMismatch("state coefficients must match the grid shape"))
        aeg isa ElementGridArray && check_backend(aeg.weights,ψ)
        new{typeof(ψ), T, N}(aeg, ψ, unit)
    end
end

function Base.show(io::IO,qs::QuantumState)
    print(io,"QuantumState(",join(size(qs)," × "),"; ",eltype(qs),", ",unit(qs),")")
end

function Base.show(io::IO,::MIME"text/plain",qs::QuantumState)
    show(io,qs)
    print(io," on ")
    show(io,get_elementgrid(qs))
end

Base.size(qs::QuantumState,args...) = size(qs.psi,args...)
Base.axes(qs::QuantumState,args...) = axes(qs.psi,args...)
Base.firstindex(qs::QuantumState,args...) = firstindex(qs.psi,args...)
Base.lastindex(qs::QuantumState,args...) = lastindex(qs.psi,args...)
Base.eltype(qs::QuantumState) = eltype(qs.psi)
"""
    get_values(state_or_field)

Return the underlying coefficient array, or the Cartesian tuple of arrays
for a vector field. The returned arrays alias the stored values.
"""
get_values(qs::QuantumState) = qs.psi

QuantumState(grid::AbstractElementGrid,f;unit=NoUnits) =
    QuantumState(grid,sample_grid(r -> potential_value(f(r...),unit),grid),unit)

function QuantumState(grid::ElementGridArray,state::QuantumState)
    return QuantumState(grid,transfer_coefficients(grid,get_elementgrid(state),get_values(state)),unit(state))
end

Base.getindex(qs::QuantumState, ind...) = qs.psi[ind...]
Base.setindex!(qs::QuantumState, X, ind...) = Base.setindex!(qs.psi, X, ind...)

Base.similar(qs::QuantumState,::Type{T}=eltype(qs)) where T =
    QuantumState(qs.elementgrid,similar(qs.psi,T),qs.unit)

## Unitfull 
Unitful.unit(qs::QuantumState) = qs.unit
Unitful.dimension(qs::QuantumState) = dimension(unit(qs))

function Unitful.uconvert(u::Unitful.Units, qs::QuantumState{TA, T, N}) where {TA,T,N}
    @assert dimension(u) == dimension(qs)
    u == unit(qs) && return qs
    conv = (T ∘ ustrip ∘ uconvert)(u, 1*unit(qs)) * u / unit(qs)
    return conv*qs
end

## utils

get_elementgrid(qs::QuantumState) = qs.elementgrid


equivalent_basis(a,b) = a === b

function equivalent_basis(a::ElementGridArray,b::ElementGridArray)
    a === b && return true
    return size(a) == size(b) && unit(a) == unit(b) && a.mass_matrix === b.mass_matrix &&
        all(zip(a.elements,b.elements)) do (x,y)
            (x isa ElementGridVectorLobatto) == (y isa ElementGridVectorLobatto) &&
            length(x.elements) == length(y.elements) &&
                all(zip(x.elements,y.elements)) do (e,f)
                    length(e) == length(f) && element_bounds(e) == element_bounds(f)
                end
        end
end

function compatible_storage(a,b)
    try
        check_backend(a,b)
        return true
    catch err
        err isa ArgumentError || rethrow()
        return false
    end
end

function compatible_grid(a::ElementGridArray,b::ElementGridArray)
    a === b && return true
    return equivalent_basis(a,b) && eltype(a.weights) === eltype(b.weights) &&
           compatible_storage(a.weights,b.weights)
end

coefficient_type_for(::Type{T},_) where T = T
coefficient_type_for(::Type{<:AbstractFloat},::Type{R}) where R = R
coefficient_type_for(::Type{Complex{T}},R) where T = Complex{coefficient_type_for(T,R)}
coefficient_type_for(::Type{ForwardDiff.Dual{Tag,T,N}},R) where {Tag,T,N} =
    ForwardDiff.Dual{Tag,coefficient_type_for(T,R),N}

function transfer_coefficients(grid,source_grid,values)
    equivalent_basis(grid,source_grid) ||
        throw(ArgumentError("conversion requires equivalent grid geometry, layout and mass metric"))
    old,new = eltype(source_grid.weights),eltype(grid.weights)
    T = old === new ? eltype(values) : coefficient_type_for(eltype(values),new)
    out = similar(grid,T)
    if compatible_storage(out,values)
        out .= values
    else
        # Device-to-host and cross-vendor transfer are explicit I/O boundaries.
        host = values isa Array ? values : Array(values)
        copyto!(out,eltype(host) === T ? host : T.(host))
    end
    return out
end

compatible_grid(a, b) = a === b

function check_grid(a, b)
    compatible_grid(a,b) || throw(ArgumentError("incompatible state or operator grids"))
    return nothing
end

## Operations

Base.:(*)(a::Number, qs::QuantumState) = QuantumState(get_elementgrid(qs), ustrip(a).*qs.psi, unit(qs)*unit(a))
Base.:(*)(qs::QuantumState, a::Number) = QuantumState(get_elementgrid(qs), ustrip(a).*qs.psi, unit(qs)*unit(a))
Base.:(/)(qs::QuantumState, a::Number) = QuantumState(get_elementgrid(qs), qs.psi./ustrip(a), unit(qs)/unit(a))

Base.:(*)(a::AbstractVector, qs::QuantumState) = map(x->x*qs, a )
Base.:(-)(qs::QuantumState) = -1*qs


function Base.map(f, qs::QuantumState; output_unit=unit(qs))
    return QuantumState(get_elementgrid(qs), f.(qs.psi), output_unit)
end

function Base.map!(f, qs::QuantumState; output_unit=unit(qs))
    map!(f, qs.psi, qs.psi)
    qs.unit = output_unit
    return qs
end

function Base.map!(f, qs1::QuantumState, qs2::QuantumState; output_unit=unit(qs1))
    check_grid(get_elementgrid(qs1), get_elementgrid(qs2))
    map!(f, qs1.psi, qs2.psi)
    qs1.unit = output_unit
    return qs1
end

function Base.map(f, qs1::QuantumState, qs2::QuantumState; output_unit=unit(qs1))
    check_grid(get_elementgrid(qs1), get_elementgrid(qs2))
    return QuantumState(get_elementgrid(qs1), f.(qs1.psi, qs2.psi), output_unit)
end

Base.conj(qs::QuantumState) = qs  # dont allocate new here
function Base.conj(qs::QuantumState{TA, T, N}) where {TA, T<:Complex, N}
    return map(Base.conj, qs)
end
Base.conj!(qs::QuantumState) = qs
function Base.conj!(qs::QuantumState{TA, T, N}) where {TA, T<:Complex, N}
    Base.conj!(qs.psi)
    return qs
end



function Base.:(+)(
    qs1::QuantumState{TA1, T1, N}, 
    qs2::QuantumState{TA2, T2, N}
) where{TA1, T1, TA2, T2, N}
    check_grid(get_elementgrid(qs1), get_elementgrid(qs2))
    @assert dimension(qs1) == dimension(qs2)
    T = promote_type(T1, T2)
    conv = ustrip(unit(qs1), one(T)*unit(qs2))
    return map(qs1, qs2) do a,b
        muladd(conv, b, a)
    end
end

function Base.:(-)(
    qs1::QuantumState{TA1, T1, N}, 
    qs2::QuantumState{TA2, T2, N}
) where{TA1, T1, TA2, T2, N}
    check_grid(get_elementgrid(qs1), get_elementgrid(qs2))
    @assert dimension(qs1) == dimension(qs2)
    T = promote_type(T1, T2)
    conv = -ustrip(unit(qs1), one(T)*unit(qs2))
    return map(qs1, qs2) do a,b
        muladd(conv, b, a)
    end
end



"""
    ketbra(left, right)

Return the nodal array of the pointwise product of the complex
conjugate of `left` and `right` on compatible grids.
"""
function ketbra(qs1::QuantumState{TA1, T1, N}, qs2::QuantumState{TA2, T2, N}) where{TA1, T1, TA2, T2, N}
    check_grid(get_elementgrid(qs1), get_elementgrid(qs2))
    _f(x,y) = conj(x) * y
    _f.(qs1.psi, qs2.psi)
end


"""
    braket(left::QuantumState, right::QuantumState)

Inner product in the active grid metric. The integration measure is expressed
numerically in native coordinate volume, following the QuantumState convention.
"""
function braket(left::QuantumState, right::QuantumState)
    grid = get_elementgrid(left)
    check_grid(grid,get_elementgrid(right))
    value = grid isa ElementGridArray ? metric_dot(grid,left.psi,right.psi) :
            integrate(grid,ketbra(left,right))
    return value * unit(left)*unit(right)
end

LinearAlgebra.norm(qs::QuantumState) = sqrt(real(braket(qs,qs)))

"""Scale a Galerkin state in place to unit norm in the active mass metric."""
function normalize!(qs::QuantumState)
    norm_value = sqrt(real(ustrip(braket(qs,qs))))
    isfinite(norm_value) && norm_value > 0 || throw(ArgumentError("state has invalid norm"))
    qs.psi ./= norm_value
    qs.unit = NoUnits
    return qs
end

LinearAlgebra.normalize(qs::QuantumState) =
    normalize!(QuantumState(get_elementgrid(qs),float.(qs.psi),unit(qs)))
