module HKQMMakieExt

import AtomsBase
import HKQM
import Interpolations
import Makie
import MarchingCubes
using HKQM.HelmholtzKernel: ElementGridArray, element_bounds
using HKQM.QuantumSystem: AbstractVectorField, CurrentField, ScalarField, QuantumState,
    CalculationResult, MagneticResponse, current_density, current_response, azimuthal_current,
    coordinate_in_grid, check_grid, get_elementgrid, get_values
using Unitful
using UnitfulAtomic

const VectorPlotInput = Union{AbstractVectorField,MagneticResponse,CalculationResult}
const AXES = (:x,:y,:z)

function slice_spec(grid,plane,position,index)
    spec = get((;xy=(1,2,3),xz=(1,3,2),yz=(2,3,1)),plane,nothing)
    isnothing(spec) && throw(ArgumentError("plane must be :xy, :xz or :yz"))
    horizontal,vertical,normal = spec
    coords = grid.r[normal]
    if isnothing(index)
        at = isnothing(position) ? (first(coords)+last(coords))/2 : coordinate_in_grid(grid,position)
        isfinite(at) && first(coords) <= at <= last(coords) ||
            throw(ArgumentError("slice position is outside the nodal domain"))
        # argmin(f, domain) returns the selected element of the domain.
        index = argmin(i -> abs(coords[i]-at),eachindex(coords))
    end
    index isa Integer && checkbounds(Bool,coords,index) ||
        throw(ArgumentError("invalid slice node index"))
    return (; horizontal,vertical,normal,index,location=coords[index])
end

function display_indices(n,stride,target)
    stride = isnothing(stride) ? max(1,cld(n-1,target-1)) : stride
    stride isa Integer && stride > 0 || throw(ArgumentError("stride must be a positive integer"))
    indices = collect(1:stride:n)
    last(indices) == n || push!(indices,n)
    return indices
end

function plot_indices(grid,slice,stride,target)
    return ntuple(3) do i
        !isnothing(slice) && i == slice.normal && return slice.index
        return display_indices(size(grid,i),stride,target)
    end
end

function plot_values(values,indices)
    # Materialize the gather on its own backend. Device views can otherwise
    # trigger scalar indexing when converted directly by a plotting backend.
    sampled = values[indices...]
    out = HKQM.host_values(sampled)
    all(isfinite,out) || throw(ArgumentError("plot samples contain nonfinite values"))
    return out
end

axis_unit(grid) = unit(grid) == NoUnits ? "" : " ($(unit(grid)))"
axis_label(grid,i) = string(AXES[i],axis_unit(grid))
slice_title(grid,slice) = string(AXES[slice.normal]," = ",slice.location,axis_unit(grid))
value_unit(u) = u == NoUnits ? "" : " ($u)"

function plot_axis(grid,dim,slice;figure,axis,title)
    fig = Makie.Figure(;figure...)
    ax = if dim == 3
        Makie.Axis3(fig[1,1];merge((; xlabel=axis_label(grid,1),ylabel=axis_label(grid,2),
                                    zlabel=axis_label(grid,3),aspect=:data,title),axis)...)
    else
        Makie.Axis(fig[1,1];merge((; xlabel=axis_label(grid,slice.horizontal),
                                    ylabel=axis_label(grid,slice.vertical),
                                    aspect=Makie.DataAspect(),title),axis)...)
    end
    return fig,ax
end

function HKQM.plot_grid(grid::ElementGridArray;plane=:xy,position=nothing,index=nothing,
                        figure=(;),axis=(;),kwargs...)
    slice = slice_spec(grid,plane,position,index)
    fig,ax = plot_axis(grid,2,slice;figure,axis,title=slice_title(grid,slice))
    return fig,ax,HKQM.plot_grid!(ax,grid;plane,position,index,kwargs...)
end

function HKQM.plot_grid!(ax,grid::ElementGridArray;plane=:xy,position=nothing,index=nothing,
                         nodes=true,stride=nothing,boundary_style=(;),kwargs...)
    slice = slice_spec(grid,plane,position,index)
    i,j = slice.horizontal,slice.vertical
    edges(d) = [ustrip(first(element_bounds(first(grid.elements[d].elements))));
                [ustrip(last(element_bounds(e))) for e in grid.elements[d].elements]]
    xb,yb = edges(i),edges(j)
    style = merge((;color=:gray50,linewidth=1),boundary_style)
    segments = vcat([(Makie.Point2(x,first(yb)),Makie.Point2(x,last(yb))) for x in xb],
                    [(Makie.Point2(first(xb),y),Makie.Point2(last(xb),y)) for y in yb])
    boundary = Makie.linesegments!(ax,segments;style...)
    nodes || return boundary
    x,y = map(d -> grid.r[d][display_indices(size(grid,d),stride,80)],(i,j))
    return Makie.scatter!(ax,[Makie.Point2(a,b) for a in x for b in y];
                          merge((;markersize=3,color=:black),(;kwargs...))...)
end

function component_function(component,type)
    component === :real && return real
    component === :imag && return imag
    component === :magnitude && return abs
    component in (:magnitude_squared,:abs2) && return abs2
    component === :phase && return angle
    component === :auto && type <: Real && return identity
    throw(ArgumentError("select :real, :imag, :magnitude, :magnitude_squared or :phase"))
end

function scalar_style(values,component)
    component === :phase && return (;colormap=:cyclic_mrybm_35_75_c68,colorrange=(-pi,pi))
    lo,hi = extrema(values)
    if lo < 0
        limit = max(abs(lo),abs(hi))
        return (;colormap=:balance,colorrange=(-limit,limit))
    end
    return (;colormap=:viridis,colorrange=(lo,lo == hi ? lo+one(lo) : hi))
end

function interpolant(coords,values)
    all(c -> length(c) >= 2 && all(>(0),diff(c)),coords) ||
        throw(ArgumentError("interpolation needs strictly increasing coordinate axes"))
    return Interpolations.interpolate(coords,values,Interpolations.Gridded(Interpolations.Linear()))
end

function physical_vertex(x,i)
    # MarchingCubes returns zero-based model-space coordinates. Map each
    # coordinate within its actual rectilinear cell.
    j = clamp(floor(Int,i)+1,1,length(x)-1)
    return muladd(i-(j-1),x[j+1]-x[j],x[j])
end

function isosurface!(ax,coords,values;levels,kwargs...)
    all(c -> length(c) >= 2 && all(>(0),diff(c)),coords) ||
        throw(ArgumentError("isosurfaces need increasing coordinates on all axes"))
    lo,hi = extrema(values)
    lo < hi || throw(ArgumentError("an isosurface requires a nonconstant field"))
    levels = isnothing(levels) ? (lo < 0 < hi ? (lo/2,hi/2) : ((lo+hi)/2,)) :
             levels isa Real ? (levels,) : Tuple(levels)
    !isempty(levels) && all(level -> isfinite(level) && lo < level < hi,levels) ||
        throw(ArgumentError("isosurface levels must lie inside the sampled value range"))
    T = float(promote_type(eltype(values),map(eltype,coords)...))
    march = MarchingCubes.MC(T.(values),Int32)
    points = Makie.Point3{T}[]
    faces = Makie.GeometryBasics.GLTriangleFace[]
    colors = T[]
    for level in levels
        MarchingCubes.march(march,T(level))
        offset = length(points)
        append!(faces,(Makie.GeometryBasics.GLTriangleFace((offset .+ triangle)...) for triangle in march.triangles))
        for vertex in march.vertices
            push!(points,Makie.Point3{T}(map(physical_vertex,coords,Tuple(vertex))...))
            push!(colors,T(level))
        end
    end
    isempty(faces) && throw(ArgumentError("no isosurface intersects the sampled grid"))
    return Makie.mesh!(ax,points,faces;merge((;color=colors),(;kwargs...))...)
end

# Bound the display cells by the sampled domain. Interior edges bisect adjacent nodes.
nodal_cell_edges(x) = [first(x); (x[1:end-1] .+ x[2:end]) ./ 2; last(x)]

function scalar_plot!(ax,grid,raw;mode,component,plane,position,index,stride,levels,kwargs...)
    mode in (:slice,:heatmap,:contour,:isosurface) || throw(ArgumentError("unknown scalar plot mode $mode"))
    slice = mode === :isosurface ? nothing : slice_spec(grid,plane,position,index)
    inds = plot_indices(grid,slice,stride,mode === :isosurface ? 65 : 240)
    transform = component_function(component,eltype(raw))
    values = transform.(plot_values(raw,inds))
    style = merge(scalar_style(values,component),(;kwargs...))
    if mode === :isosurface
        xyz = ntuple(i -> grid.r[i][inds[i]],3)
        return isosurface!(ax,xyz,values;levels,style...)
    end
    i,j = slice.horizontal,slice.vertical
    x,y = grid.r[i][inds[i]],grid.r[j][inds[j]]
    mode === :contour && return isnothing(levels) ? Makie.contour!(ax,x,y,values;style...) :
           Makie.contour!(ax,x,y,values;style...,levels)
    return Makie.heatmap!(ax,nodal_cell_edges(x),nodal_cell_edges(y),values;style...)
end

function scalar_plot(field;mode,component,plane=:xy,position=nothing,index=nothing,stride=nothing,
                     levels=nothing,figure=(;),axis=(;),colorbar=true,label,kwargs...)
    grid = get_elementgrid(field)
    three = mode === :isosurface
    slice = three ? nothing : slice_spec(grid,plane,position,index)
    title = three ? label : "$label · $(slice_title(grid,slice))"
    fig,ax = plot_axis(grid,three ? 3 : 2,slice;figure,axis,title)
    plot = scalar_plot!(ax,grid,get_values(field);mode,component,plane,position,index,stride,levels,kwargs...)
    colorbar && mode in (:slice,:heatmap,:contour) && Makie.Colorbar(fig[1,2],plot;label)
    return fig,ax,plot
end

function component_unit(u,component)
    component === :phase && return " (rad)"
    component in (:magnitude_squared,:abs2) && return value_unit(u^2)
    return value_unit(u)
end

function HKQM.plot_wave_function(s::QuantumState;mode=:slice,component=:auto,kwargs...)
    label = "Wave function"*component_unit(unit(s),component)
    return scalar_plot(s;mode,component,label,kwargs...)
end

function HKQM.plot_scalar_field(f::ScalarField;mode=:slice,component=:auto,kwargs...)
    label = "Field"*component_unit(unit(f),component)
    return scalar_plot(f;mode,component,label,kwargs...)
end

HKQM.plot_wave_function!(ax,s::QuantumState;mode=:slice,component=:auto,kwargs...) =
    HKQM.plot_scalar_field!(ax,ScalarField(s);mode,component,kwargs...)

function HKQM.plot_scalar_field!(ax,f::ScalarField;mode=:slice,component=:auto,plane=:xy,
                                 position=nothing,index=nothing,stride=nothing,levels=nothing,kwargs...)
    return scalar_plot!(ax,get_elementgrid(f),get_values(f);mode,component,plane,position,index,
                        stride,levels,kwargs...)
end

selected_current(input::CurrentField;orbital=nothing,component=:total) =
    isnothing(orbital) && component === :total ? input :
    throw(ArgumentError("select orbital/component on the calculation result"))
selected_current(input::MagneticResponse;kwargs...) = current_response(input;kwargs...)
selected_current(input::CalculationResult;kwargs...) = current_density(input;kwargs...)

function circulation_field(j::CurrentField,circulation,axis,center)
    isnothing(circulation) && return nothing
    circulation in (:signed,:diatropic,:paratropic) ||
        throw(ArgumentError("circulation must be :signed, :diatropic or :paratropic"))
    return azimuthal_current(j,axis;center)
end

function circulation_samples(signed,kind,indices)
    values = plot_values(get_values(signed),indices)
    return values, kind === :signed ? nothing : kind === :diatropic ? values .< 0 : values .> 0
end

function vector_data(field,inds,shown)
    arrays = get_values(field)
    scale = field isa CurrentField ? ustrip(field.scale) : 1
    return map(i -> scale .* plot_values(arrays[i],inds),shown)
end

function vector_plot!(ax,field;slice,mode,dimension,stride,glyphscale,scale,
                      signed,circulation,kwargs...)
    grid = get_elementgrid(field)
    shown = dimension == 3 ? (1,2,3) : (slice.horizontal,slice.vertical)
    target = dimension == 3 ? 24 : mode === :streamlines ? 160 : 32
    inds = plot_indices(grid,slice,stride,target)
    coords = map(i -> grid.r[i][inds[i]],shown)
    values = vector_data(field,inds,shown)
    signed_values,mask = isnothing(signed) ? (nothing,nothing) :
                         circulation_samples(signed,circulation,inds)
    isnothing(mask) || (values = map(v -> ifelse.(mask,v,zero(eltype(v))),values))
    if all(v -> all(iszero,v),values)
        Point = dimension == 3 ? Makie.Point3 : Makie.Point2
        return Makie.scatter!(ax,Point{eltype(first(coords))}[];visible=false)
    end
    if mode === :streamlines
        functions = map(v -> interpolant(coords,v),values)
        domains = map(c -> (first(c),last(c)),coords)
        Vec = dimension == 2 ? Makie.Vec2 : Makie.Vec3
        function vector_at(position::Vararg{Number,N}) where N
            xyz = map((value,bounds) -> clamp(value,bounds...),position,domains)
            return Vec(map(f -> f(xyz...),functions)...)
        end
        return Makie.streamplot!(ax,vector_at,domains...;kwargs...)
    end
    mode === :arrows || throw(ArgumentError("unknown vector plot mode $mode"))
    scale in (:magnitude,:direction) || throw(ArgumentError("scale must be :magnitude or :direction"))
    magnitudes = sqrt.(sum(v -> abs2.(v),values))
    if scale === :direction
        denom = ifelse.(iszero.(magnitudes),one(eltype(magnitudes)),magnitudes)
        values = map(v -> v ./ denom,values)
    end
    pts,vecs = dimension == 3 ? (Makie.Point3,Makie.Vec3) : (Makie.Point2,Makie.Vec2)
    positions = map(p -> pts(p...),collect(Iterators.product(coords...)))
    vectors = map(vecs,values...)
    if isnothing(glyphscale)
        width = minimum(c -> last(c)-first(c),coords)/max(1,maximum(length,coords)-1)
        largest = scale === :direction ? 1 : maximum(magnitudes)
        glyphscale = iszero(largest) ? 1 : width/largest
    end
    # Keep zero vectors out of arrow geometry, which may normalize directions internally.
    keep = vec(magnitudes .> 0)
    color = isnothing(signed_values) ? :black : vec(signed_values)[keep]
    style = isnothing(signed_values) ? (;color) : merge(scalar_style(signed_values,:real),(;color))
    arrow = dimension == 3 ? Makie.arrows3d! : Makie.arrows2d!
    return arrow(ax,vec(positions)[keep],vec(vectors)[keep];
                 merge(style,(;lengthscale=glyphscale),(;kwargs...))...)
end

function overlay!(ax,grid,dimension,slice,system,centers,style)
    isnothing(system) && isnothing(centers) && return nothing
    points = isnothing(system) ? [] : [Tuple(AtomsBase.position(system,i)) for i in 1:length(system)]
    if !isnothing(centers)
        # Explicit potential centers follow the atomic potential convention.
        append!(points,[map(x -> x isa Real ? x*u"bohr" : x,Tuple(r)) for r in centers])
    end
    all(p -> length(p) == 3,points) || throw(ArgumentError("overlay centers need three coordinates"))
    positions = [map(x -> coordinate_in_grid(grid,x),p) for p in points]
    xy = if dimension == 3
        [Makie.Point3(p...) for p in positions]
    else
        [Makie.Point2(p[slice.horizontal],p[slice.vertical]) for p in positions]
    end
    return Makie.scatter!(ax,xy;merge((;color=:orange,markersize=10,strokewidth=1),style)...)
end

function vector_plot(field;figure=(;),axis=(;),mode=:arrows,dimension=2,plane=:xy,
                     position=nothing,index=nothing,circulation=nothing,circulation_axis=nothing,
                     center=(0,0,0),kwargs...)
    grid = get_elementgrid(field)
    dimension in (2,3) || throw(ArgumentError("dimension must be 2 or 3"))
    slice = dimension == 2 ? slice_spec(grid,plane,position,index) : nothing
    label = field isa CurrentField ? "Current"*value_unit(unit(field)) : "Field"*value_unit(unit(field))
    title = isnothing(slice) ? label : "$label · $(slice_title(grid,slice))"
    if !isnothing(circulation)
        field isa CurrentField || throw(ArgumentError("circulation requires a CurrentField"))
        axis_used = isnothing(circulation_axis) ? get(field.metadata,:direction,nothing) : circulation_axis
        title *= "\n$circulation · axis $axis_used · center $center (numeric lengths in bohr)"
    end
    fig,ax = plot_axis(grid,dimension,slice;figure,axis,title)
    plot = HKQM.plot_vector_field!(ax,field;mode,dimension,plane,position,index,
                                  circulation,circulation_axis,center,kwargs...)
    return fig,ax,plot
end

HKQM.plot_vector_field(field::AbstractVectorField;kwargs...) = vector_plot(field;kwargs...)

function HKQM.plot_vector_field!(ax,field::AbstractVectorField;mode=:arrows,dimension=2,
                                 plane=:xy,position=nothing,index=nothing,stride=nothing,glyphscale=nothing,
                                 scale=:magnitude,circulation=nothing,circulation_axis=nothing,
                                 center=(0,0,0),system=nothing,centers=nothing,
                                 overlay_style=(;),background=nothing,background_style=(;),kwargs...)
    grid = get_elementgrid(field)
    dimension in (2,3) || throw(ArgumentError("dimension must be 2 or 3"))
    slice = dimension == 2 ? slice_spec(grid,plane,position,index) : nothing
    signed = if isnothing(circulation)
        nothing
    else
        field isa CurrentField || throw(ArgumentError("circulation requires a CurrentField"))
        circulation_field(field,circulation,circulation_axis,center)
    end
    if !isnothing(background)
        dimension == 2 || throw(ArgumentError("a scalar background requires a 2D slice"))
        background isa ScalarField || throw(ArgumentError("background must be a ScalarField"))
        check_grid(grid,get_elementgrid(background))
        HKQM.plot_scalar_field!(ax,background;plane,position,index,merge((;stride=1),background_style)...)
    end
    plot = vector_plot!(ax,field;slice,mode,dimension,stride,glyphscale,scale,signed,circulation,kwargs...)
    overlay!(ax,grid,dimension,slice,system,centers,overlay_style)
    return plot
end

function HKQM.plot_current(input::VectorPlotInput;orbital=nothing,component=:total,kwargs...)
    return vector_plot(selected_current(input;orbital,component);kwargs...)
end

function HKQM.plot_current!(ax,input::VectorPlotInput;orbital=nothing,component=:total,kwargs...)
    return HKQM.plot_vector_field!(ax,selected_current(input;orbital,component);kwargs...)
end

end
