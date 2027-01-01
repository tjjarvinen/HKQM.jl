



"""
    QuantumState{TA,TE}

Type to hold and manipulate quantum states

# Fields
- `elementgrid::TG`  : grid where quantum state is "=basis"
- `psi::TA`            : array holding "values"
- `unit::Unitful.FreeUnits`  : unit for quantum state

# Creation
    QuantumState(ceg, ψ::AbstractArray{<:Any,6}, unit::Unitful.FreeUnits=NoUnits)

# Example
```jldoctest
julia> ceg = CubicElementGrid(5u"Å", 2, 32)
Cubic elements grid with 2^3 elements with 32^3 Gauss points

julia> ψ = QuantumState(ceg, ones(size(ceg)))
Quantum state

julia> normalize!(ψ)
Quantum state

julia> bracket(ψ, ψ) ≈ 1
true

julia> ϕ = ψ + 2ψ
Quantum state

julia> bracket(ψ, ϕ) ≈ 3
true

julia> unit(ψ)


julia> unit(1u"bohr"*ψ)
a₀
```
"""
mutable struct QuantumState{TA,TE} <: AbstractQuantumState{TE}
    elementgrid::AbstractElementGrid
    psi::TA
    unit::Unitful.FreeUnits
    function QuantumState(ceg, ψ::AbstractArray{<:Any,6}, unit::Unitful.FreeUnits=NoUnits)
        @assert size(ceg) == size(ψ)
        new{typeof(ψ),eltype(ψ)}(ceg, ψ, unit)
    end
end

QuantumState(op::AbstractScalarOperator) = QuantumState(get_elementgrid(op), get_values(op), unit(op))

array_type(qs::QuantumState) = typeof(qs.psi)
"""
    convert_array_type(array_type, object)

Convert the storage of a top-level state or sampled operator to `array_type`.
"""
convert_array_type(T, qs::QuantumState) = QuantumState(get_elementgrid(qs), T(qs.psi), qs.unit)

"""
    convert_variable_type(T, qs::QuantumState; elementgrid=true)

Converts variable of the `QuantumState`.
Will not convert the elementgrid unless set to true.
"""
function convert_variable_type(T, qs::QuantumState; elementgrid=true)
    tmp = T.(qs.psi)
    if elementgrid == true
        et = convert_variable_type(T, get_elementgrid(qs))
        return QuantumState(et, tmp, unit(qs))
    else
        return QuantumState( get_elementgrid(qs), tmp, unit(qs) )
    end
end

function Base.show(io::IO, ::MIME"text/plain", ::AbstractQuantumState)
    print(io, "Quantum state")
end

function Base.show(io::IO, ::AbstractQuantumState)
    print(io, "Quantum state")
end

Base.size(qs::QuantumState) = size(qs.psi)


Base.getindex(qs::QuantumState, ind...) = qs.psi[ind...]
Base.setindex!(qs::QuantumState, X, ind...) = Base.setindex!(qs.psi, X, ind...)

Base.similar(qs::QuantumState) = QuantumState(qs.elementgrid, qs.psi)
Unitful.unit(qs::QuantumState) = qs.unit
Unitful.dimension(qs::QuantumState) = dimension(unit(qs))

function Unitful.uconvert(u::Unitful.Units, qs::QuantumState)
    @assert dimension(u) == dimension(qs)
    u == unit(qs) && return qs
    T = (eltype ∘ eltype)(get_elementgrid(qs))  # make sure type is correct
    conv = (T ∘ ustrip ∘ uconvert)(u, 1*unit(qs)) * u / unit(qs)
    return conv*qs
end

function normalize!(qs::QuantumState)
    N² = bracket(qs, qs)
    if real(N²) > 1e-10
        qs.psi .*= 1/√N²
    end
    return qs
end


function Base.:(+)(qs1::QuantumState{<:Any,<:Any}, qs2::QuantumState{<:Any,<:Any})
    @assert dimension(qs1) == dimension(qs2)
    @assert size(qs1) == size(qs2)
    if unit(qs1) == unit(qs2)
        return QuantumState(qs1.elementgrid, qs1.psi.+qs2.psi, unit(qs1))
    else
        return qs1 + uconvert(unit(qs1), qs2)
    end
end

function Base.:(-)(qs1::QuantumState{<:Any,<:Any}, qs2::QuantumState{<:Any,<:Any})
    @assert dimension(qs1) == dimension(qs2)
    @assert size(qs1) == size(qs2)
    return QuantumState(qs1.elementgrid, qs1.psi.-qs2.psi, unit(qs1))
end

"""
    ⋆(qs1::QuantumState{<:Any,<:Any}, qs2::QuantumState{<:Any,<:Any})
    ketbra(qs1::QuantumState{<:Any,<:Any}, qs2::QuantumState{<:Any,<:Any})

Return probability density ψ†ψ = |ψ><ψ|, as an array type the QuantumStates use.

To get "⋆" use "star"

## Example
```julia
julia> ψ⋆ψ;
```
"""
function ketbra(qs1::QuantumState{<:Any,<:Any}, qs2::QuantumState{<:Any,<:Any})
    @assert size(qs1) == size(qs2)
    _f(x,y) = conj(x) * y
    _f.(qs1.psi, qs2.psi)
end

"""
Alias for the top-level `ketbra` operation.
"""
const ⋆ = ketbra

Base.:(*)(a::Number, qs::QuantumState) = QuantumState(qs.elementgrid, ustrip(a).*qs.psi, unit(qs)*unit(a))
Base.:(*)(qs::QuantumState, a::Number) = QuantumState(qs.elementgrid, ustrip(a).*qs.psi, unit(qs)*unit(a))
Base.:(/)(qs::QuantumState, a::Number) = QuantumState(qs.elementgrid, qs.psi./ustrip(a), unit(qs)/unit(a))

Base.:(*)(a::AbstractVector, qs::QuantumState) = map(x->x*qs, a )
Base.:(-)(qs::QuantumState) = -1*qs

Base.conj(qs::QuantumState) = qs
Base.conj(qs::QuantumState{Any, Complex}) = QuantumState(qs.elementgrid, conj.(qs.psi), unit(qs))
Base.conj!(qs::QuantumState) = qs
function Base.conj!(qs::QuantumState{Any, Complex})
    conj!.(qs.psi)
    return qs
end


"""
Return the grid associated with a top-level state, determinant or operator.
For `get_elementgrid(grid, axis)`, return the requested axis grid.
"""
get_elementgrid(qs::QuantumState) = qs.elementgrid



##

abstract type AbstractSlaterDeterminant <: AbstractVector{QuantumState} end


"""
A block of top-level orbitals for the element-local restricted HF interface.
"""
struct SlaterDeterminant <: AbstractSlaterDeterminant
    orbitals::Vector{QuantumState}
    function SlaterDeterminant(orbitals::AbstractVector; orthogonalize=true)
        function _gram_schmit(orbitals::AbstractVector)
            out = []
            push!(out, orbitals[begin])
            for i in 2:length(orbitals)
                tmp = sum( x -> bracket(out[x], orbitals[i])*out[x], 1:i-1 )
                push!(out, orbitals[i] - tmp)
            end
            return normalize!.(out)
        end
        # We are changing orbitals so we need to take deepcopy
        tmp = deepcopy.(orbitals)
        if orthogonalize    
            new( _gram_schmit(tmp) )
        else
            new( normalize.(tmp) )
        end
    end
end

function SlaterDeterminant(orbitals::QuantumState...)
    return SlaterDeterminant(collect(orbitals))
end 


function Base.show(io::IO, ::MIME"text/plain", s::SlaterDeterminant)
    print(io, "SlaterDetermiant $(length(s.orbitals)) orbitals")
end

function Base.show(io::IO, s::SlaterDeterminant)
    print(io, "SlaterDetermiant $(length(s.orbitals)) orbitals")
end

Base.length(sd::SlaterDeterminant) = length(sd.orbitals)
Base.size(sd::SlaterDeterminant) = size(sd.orbitals)

get_elementgrid(sd::SlaterDeterminant) = get_elementgrid(sd.orbitals[1])

Base.getindex(sd::SlaterDeterminant, i) = sd.orbitals[i]