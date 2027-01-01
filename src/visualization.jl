using .HelmholtzKernel: HelmholtzKernel
using .QuantumSystem: QuantumSystem
import WriteVTK
import TOML

const VisualField = Union{QuantumSystem.ScalarField,QuantumSystem.AbstractVectorField,
                          QuantumSystem.QuantumState}

export export_vtk
export plot_grid, plot_grid!, plot_wave_function, plot_wave_function!
export plot_scalar_field, plot_scalar_field!, plot_vector_field, plot_vector_field!
export plot_current, plot_current!

for name in (:plot_grid,:plot_grid!,:plot_wave_function,:plot_wave_function!,
             :plot_scalar_field,:plot_scalar_field!,:plot_vector_field,:plot_vector_field!,
             :plot_current,:plot_current!)
    unavailable = "load a Makie backend such as GLMakie, CairoMakie or WGLMakie to use $name"
    unsupported = "unsupported arguments for $name"
    @eval function $name(args...;kwargs...)
        throw(ArgumentError(isnothing(Base.get_extension(@__MODULE__,:HKQMMakieExt)) ?
                            $unavailable : $unsupported))
    end
end

"""
    plot_grid(grid; plane=:xy, position=nothing, index=nothing, kwargs...)

Plot a slice of the element grid. Select a coordinate or node index along
the normal axis. Returns the figure, axis and plot. Requires a Makie backend.
"""
plot_grid

"""
    plot_grid!(axis, grid; kwargs...)

Draw the grid slice on an existing Makie axis. See `plot_grid` for slice selection.
"""
plot_grid!

"""
    plot_scalar_field(field; mode=:slice, plane=:xy, position=nothing, kwargs...)

Plot nodal scalar data with Makie. Slice and contour modes use the nearest
node to `position`, specified in native lengths or with explicit units.
Use `stride` to subsample, or `mode=:isosurface` for a 3D view.
Returns the figure, axis and plot.
"""
plot_scalar_field

"""
    plot_scalar_field!(axis, field; kwargs...)

Add a scalar field layer to an existing Makie axis. See `plot_scalar_field`.
"""
plot_scalar_field!

"""
    plot_wave_function(state; mode=:slice, component=:auto, kwargs...)

Plot an orbital with Makie. Choose a complex component such as `:real`,
`:imag` or `:magnitude`. Use `mode=:isosurface` for the spatial shape
or use `plane` and `position` for a slice. Returns the figure, axis and plot.
"""
plot_wave_function

"""
    plot_wave_function!(axis, state; kwargs...)

Add an orbital to an existing Makie axis. See `plot_wave_function`.
"""
plot_wave_function!

"""
    plot_vector_field(field; mode=:arrows, dimension=2, plane=:xy, kwargs...)

Plot arrows or streamlines with Makie. In two dimensions, `position` or
`index` selects a slice. `stride` controls arrow sampling. Supply `system`
or `centers` for a geometry overlay. Returns the figure, axis and plot.
"""
plot_vector_field

"""
    plot_vector_field!(axis, field; kwargs...)

Add a vector field layer to an existing Makie axis. See `plot_vector_field`.
"""
plot_vector_field!

"""
    plot_current(input; orbital=nothing, component=:total, kwargs...)

Plot a current field or the current extracted from a magnetic response.
Select a Cartesian slice with `plane` and `position`. Use `circulation=:signed`
to color arrows by azimuthal current, with `circulation_axis` specifying
the axis or defaulting to response metadata. `centers` or `system` overlays
the geometry. Returns the figure, axis and plot. Requires a Makie backend.
"""
plot_current

"""
    plot_current!(axis, input; kwargs...)

Add current to an existing Makie axis. See `plot_current` for orbital,
component and circulation controls.
"""
plot_current!

const VTKNumber = Union{Float32,Float64,Int8,UInt8,Int16,UInt16,Int32,UInt32,Int64,UInt64}
host_values(a::Array) = a
host_values(a) = Array(a)

metadata_value(x::Symbol) = string(x)
metadata_value(x::Union{Number,AbstractString,Bool}) = x
metadata_value(x::Unitful.AbstractQuantity) = metadata_value(vtk_scale(x))
metadata_value(x::NamedTuple) = Dict(string(k)=>metadata_value(v) for (k,v) in pairs(x) if !isnothing(v))
metadata_value(x::AbstractDict) = Dict(string(k)=>metadata_value(v) for (k,v) in pairs(x) if !isnothing(v))
metadata_value(x::Union{Tuple,AbstractVector}) = [metadata_value(v) for v in x]

vtk_unit(x) = unit(x) == NoUnits ? "1" : string(unit(x))
function vtk_scale(x)
    si = upreferred(x)
    return (;value=ustrip(x),unit=vtk_unit(x),si_value=ustrip(si),si_unit=vtk_unit(si))
end

function vtk_entry(grid,name,value)
    data,scale,attributes = if value isa VisualField
        QuantumSystem.check_grid(grid,QuantumSystem.get_elementgrid(value))
        components = QuantumSystem.get_values(value)
        value isa QuantumSystem.CurrentField ? (components,value.scale,value.metadata) :
            (components,1*unit(value),(;))
    elseif value isa AbstractArray
        size(value) == size(grid) || throw(DimensionMismatch("field $name must match the grid shape"))
        HelmholtzKernel.check_backend(grid.weights,value)
        (value,1,(;))
    else
        throw(ArgumentError("unsupported VTK field $name"))
    end
    vector = data isa Tuple
    T = vector ? promote_type(map(eltype,data)...) : eltype(data)
    valid = T <: VTKNumber || (!vector && T <: Complex{<:VTKNumber})
    valid || throw(ArgumentError("VTK field $name has unsupported coefficient type $T"))
    names = T <: Complex ? (name*"_real",name*"_imag") : (name,)
    info = merge((; arrays=names,representation=vector ? "vector" : T <: Complex ? "complex" : "scalar",
                   scale=vtk_scale(scale)),attributes)
    return (;names,data,info)
end

"""
    export_vtk(path, field; name=nothing, kwargs...)
    export_vtk(path; fields, grid=nothing, compress=true, metadata=(;))

Write all original nodes of a 3D grid using binary rectilinear VTK. Named
point data may contain scalar/vector fields, currents, states or compatible
arrays. Complex scalar data is written as `name_real` and `name_imag`.
The returned path includes the `.vtr` extension. A `.vtr.toml` companion
records per-coefficient native and SI scales and response metadata.
"""
function export_vtk(path::AbstractString,field::VisualField;name=nothing,kwargs...)
    default = field isa QuantumSystem.QuantumState ? :wave_function :
              field isa QuantumSystem.CurrentField ? :current :
              field isa QuantumSystem.AbstractVectorField ? :vector : :scalar
    key = isnothing(name) ? default : Symbol(name)
    return export_vtk(path;fields=NamedTuple{(key,)}((field,)),kwargs...)
end

function export_vtk(path::AbstractString;fields,grid=nothing,compress=true,metadata=(;))
    isempty(fields) && throw(ArgumentError("provide at least one named VTK field"))
    if isnothing(grid)
        for value in values(fields)
            value isa VisualField || continue
            grid = QuantumSystem.get_elementgrid(value)
            break
        end
    end
    grid isa HelmholtzKernel.ElementGridArray && ndims(grid) == 3 ||
        throw(ArgumentError("VTK export needs a three-dimensional grid"))
    all(r -> all(isfinite,r) && all(>(0),diff(r)),grid.r) ||
        throw(ArgumentError("rectilinear axes must be finite and strictly increasing"))
    eltype(grid.weights) <: VTKNumber || throw(ArgumentError("VTK cannot store these coordinate types"))
    entries = [string(name)=>vtk_entry(grid,string(name),value) for (name,value) in pairs(fields)]
    names = Iterators.flatten(entry.names for (_,entry) in entries)
    allunique(names) || throw(ArgumentError("VTK output array names must be distinct"))
    info = metadata_value((; version=1,coordinate_scale=vtk_scale(1*unit(grid)),
        shape=size(grid),point_order="x fastest, then y, then z",vector_order=("x","y","z"),
        fields=Dict(name=>entry.info for (name,entry) in entries),metadata))
    labels = sprint(io -> TOML.print(io,info;sorted=true))
    # WriteVTK appends .vtr according to the rectilinear coordinate inputs.
    stem = endswith(path,".vtr") ? chop(path;tail=4) : path
    paths = WriteVTK.vtk_grid(stem,grid.r...;append=true,compress) do vtk
        for (_,entry) in entries
            names,data = entry.names,entry.data
            if data isa Tuple
                vtk[only(names),WriteVTK.VTKPointData()] = map(host_values,data)
            elseif length(names) == 2
                values = host_values(data)
                vtk[names[1],WriteVTK.VTKPointData()] = real.(values)
                vtk[names[2],WriteVTK.VTKPointData()] = imag.(values)
            else
                vtk[only(names),WriteVTK.VTKPointData()] = host_values(data)
            end
        end
    end
    file = only(paths)
    write(file*".toml",labels)
    return file
end
