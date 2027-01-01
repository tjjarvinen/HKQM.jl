abstract type AbstractVectorField end

"""
    VectorField(grid, (vx,vy,vz); unit=NoUnits)
    VectorField(x::ScalarField, y::ScalarField, z::ScalarField)
    VectorField(grid, field::AbstractVectorField)

Cartesian nodal field with components in xyz order and a common physical unit.
Indexing a vector field returns a `ScalarField` for that component.
The grid-and-field form copies the components to an equivalent basis.
"""
struct VectorField{F} <: AbstractVectorField
    components::F
    function VectorField(components::NTuple{3,ScalarField})
        first = components[1]
        for field in components
            check_grid(get_elementgrid(first),get_elementgrid(field))
        end
        fields = map(f -> uconvert(unit(first),f),components)
        return new{typeof(fields)}(fields)
    end
end

VectorField(x::ScalarField,y::ScalarField,z::ScalarField) = VectorField((x,y,z))
VectorField(grid,values::NTuple{3,AbstractArray};unit=NoUnits) =
    VectorField(map(v -> ScalarField(grid,v;unit),values))
VectorField(grid::ElementGridArray,field::AbstractVectorField) =
    VectorField(ntuple(i -> ScalarField(grid,field[i]),3))

get_values(field::VectorField) = map(get_values,field.components)
get_elementgrid(field::VectorField) = get_elementgrid(field[1])
Unitful.unit(field::VectorField) = unit(field[1])
Base.getindex(field::VectorField,i::Integer) = field.components[i]
Base.firstindex(::AbstractVectorField) = 1
Base.lastindex(::AbstractVectorField) = 3
Base.length(::AbstractVectorField) = 3
Base.size(field::AbstractVectorField,args...) = size(get_elementgrid(field),args...)
Base.eltype(field::AbstractVectorField) = promote_type(map(eltype,get_values(field))...)
Unitful.dimension(field::AbstractVectorField) = dimension(unit(field))
Base.iterate(field::AbstractVectorField,i=1) = i > 3 ? nothing : (field[i],i+1)
Base.similar(field::AbstractVectorField,::Type{T}=eltype(field)) where T =
    VectorField(ntuple(i -> similar(field[i],T),3))
Base.show(io::IO,field::VectorField) =
    print(io,"VectorField(",join(size(field)," × "),"; ",eltype(field),", ",unit(field),")")
Unitful.uconvert(u::Unitful.Units,field::AbstractVectorField) =
    VectorField(ntuple(i -> uconvert(u,field[i]),3))

for op in (:+,:-)
    @eval Base.$op(a::AbstractVectorField,b::AbstractVectorField) =
        VectorField(ntuple(i -> $op(a[i],b[i]),3))
end
for op in (:*,:/)
    @eval Base.$op(a::AbstractVectorField,b::Union{Number,ScalarField}) =
        VectorField(ntuple(i -> $op(a[i],b),3))
end
Base.:*(a::Union{Number,ScalarField},b::AbstractVectorField) = b*a
Base.:-(v::AbstractVectorField) = -1*v
dot(a::AbstractVectorField,b::AbstractVectorField) = sum(i -> conj(a[i])*b[i],1:3)
cross(a::AbstractVectorField,b::AbstractVectorField) = VectorField(ntuple(3) do d
    i,j = mod1(d+1,3),mod1(d+2,3)
    a[i]*b[j] - a[j]*b[i]
end)

for (apply,args) in ((:apply_poisson,()),(:apply_helmholtz,(:k,)),
                     (:solve_poisson,()),(:solve_helmholtz,(:k,)))
    @eval function HelmholtzKernel.$apply(grid::ElementGridArray,field::ScalarField,$(args...);kwargs...)
        check_grid(grid,get_elementgrid(field))
        values = $apply(grid,get_values(field),$(args...);kwargs...)
        return ScalarField(grid,values;unit=unit(field)*unit(grid)^2)
    end
    @eval HelmholtzKernel.$apply(field::ScalarField,$(args...);kwargs...) =
        $apply(get_elementgrid(field),field,$(args...);kwargs...)
end

"""Positive free-space convolution operators. Length is expressed in the grid's native unit."""
struct PoissonOperator <: AbstractOperator{1} end
"""
    HelmholtzOperator(k)

Apply the positive Yukawa kernel to a state. Supply `k` in inverse native
length or with explicit inverse-length units.
"""
struct HelmholtzOperator{K} <: AbstractOperator{1}
    k::K
end
(p::PoissonOperator)(s::QuantumState) = QuantumState(apply_poisson(ScalarField(s)))
(h::HelmholtzOperator)(s::QuantumState) = QuantumState(apply_helmholtz(ScalarField(s),h.k))
Base.adjoint(op::Union{PoissonOperator,HelmholtzOperator}) = op
Unitful.dimension(::Union{PoissonOperator,HelmholtzOperator}) = dimension(u"m"^2)

function HelmholtzKernel.integrate(field::ScalarField)
    grid = get_elementgrid(field)
    values = get_values(field)
    # Integrating the finite-element interpolant is the mass-metric pairing
    # with a constant. The assembled nodal quadrature weights give its row sums.
    return sum(get_weight(grid) .* values)*unit(field)*unit(grid)^ndims(grid)
end

function field_derivative(field,axis)
    grid = get_elementgrid(field)
    derivative = (derivative_x,derivative_y,derivative_z)[axis]
    T = float(promote_type(eltype(field),eltype(grid.weights)))
    values = T === eltype(field) ? get_values(field) : T.(get_values(field))
    return ScalarField(grid,derivative(grid,values);unit=unit(field)/unit(grid))
end

"""Differentiate element polynomials, averaging derivative traces at shared nodes."""
gradient(field::ScalarField) = VectorField(ntuple(i -> field_derivative(field,i),3))
"""
    divergence(field)

Sum the Cartesian derivatives of the matching vector components. The
result has the original units divided by native length.
"""
divergence(field::AbstractVectorField) = sum(i -> field_derivative(field[i],i),1:3)
"""
    curl(field)

Return the Cartesian curl as a vector field using nodal differentiation.
"""
curl(field::AbstractVectorField) = VectorField(ntuple(3) do d
    i,j = mod1(d+1,3),mod1(d+2,3)
    field_derivative(field[j],i) - field_derivative(field[i],j)
end)
