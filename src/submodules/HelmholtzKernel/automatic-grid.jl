const GRID_RESOLUTION_BOHR = (; low=4,medium=3,high=2)
const GRID_PADDING_BOHR = (; low=4,medium=6,high=8)

bohr_length(x::Real) = x
bohr_length(x::Unitful.Length) = ustrip(u"bohr",x)

preset_length(preset::Symbol,options) = hasproperty(options,preset) ? getproperty(options,preset) :
    throw(ArgumentError("choose a preset from $(keys(options))"))
preset_length(length,_) = bohr_length(length)

"""
    generate_grid([T=Float64], positions; resolution=:medium, padding=:medium,
                  target_width=nothing, npoints=9, array_type=Array, kwargs...)

Build a three-dimensional Lobatto grid around the geometry, in bohr. Numeric
coordinates, padding and target widths are in bohr. Resolution presets target
widths 4, 3 and 2 bohr. Padding presets extend each side by 4, 6 and 8 bohr.
`target_width` and `padding` also accept three per-axis lengths. The presets
are starting heuristics for grid selection.
"""
function generate_grid(::Type{T},positions;resolution=:medium,padding=:medium,
                       target_width=nothing,npoints=9,array_type=Array,kwargs...) where {T<:AbstractFloat}
    width = isnothing(target_width) ? preset_length(resolution,GRID_RESOLUTION_BOHR) : target_width
    extension = padding isa Symbol ? preset_length(padding,GRID_PADDING_BOHR) : padding
    lengths(x) = x isa Number ? ntuple(_ -> bohr_length(x),3) : Tuple(bohr_length.(x))
    widths,pads = lengths(width),lengths(extension)
    for (name,values) in (("target width",widths),("padding",pads))
        length(values) == 3 && all(v -> isfinite(v) && v > 0,values) ||
            throw(ArgumentError("$name must be finite and positive on all three axes"))
    end
    coords = map(collect(positions)) do r
        length(r) == 3 || throw(ArgumentError("each position must have three coordinates"))
        xyz = Tuple(bohr_length.(r))
        all(isfinite,xyz) || throw(ArgumentError("positions must be finite"))
        xyz
    end
    isempty(coords) && throw(ArgumentError("provide at least one position"))
    nodes = axis_counts(npoints,2,"npoints")
    cache = Dict{Tuple,AbstractElementGrid{T,1}}()
    axes = ntuple(3) do i
        lo,hi = extrema(r -> r[i],coords)
        a,b = (lo-pads[i])*u"bohr",(hi+pads[i])*u"bohr"
        ne = max(1,ceil(Int,ustrip(u"bohr",b-a)/widths[i]))
        get!(cache,(a,b,ne,nodes[i])) do
            ev = ElementVector(range(a,b;length=ne+1)...)
            ElementGridVectorLobatto(T,ev,nodes[i])
        end
    end
    return ElementGridArray(axes...;array_type,kwargs...)
end

generate_grid(positions;number_type=Float64,kwargs...) = generate_grid(number_type,positions;kwargs...)

function generate_grid(T::Type{<:AbstractFloat},system::AtomsBase.AbstractSystem;kwargs...)
    AtomsBase.n_dimensions(system) == 3 || throw(ArgumentError("grid geometry must be three-dimensional"))
    any(AtomsBase.periodicity(system)) && throw(ArgumentError("automatic grids require isolated geometry"))
    return generate_grid(T,(AtomsBase.position(system,i) for i in 1:length(system));kwargs...)
end
