using CairoMakie
using LinearAlgebra: norm
import HKQM
using HKQM.QuantumSystem

function plot_current(j::CurrentField;axis=3,plane=nothing,stride=2,glyphscale=1,
                      circulation_axis=nothing,center=(0,0,0))
    axis in 1:3 && stride > 0 || throw(ArgumentError("invalid plane axis or stride"))
    grid = j.grid
    coords = Tuple(grid.r) ./ HKQM.QuantumSystem.coulomb_scale(grid,eltype(grid.weights))
    index = isnothing(plane) ? argmin(abs.(coords[axis])) : plane
    b,c = filter(!=(axis),(1,2,3))
    inds = ntuple(d -> d == axis ? index : 1:stride:length(coords[d]),3)
    x,y = coords[b][inds[b]],coords[c][inds[c]]
    u = Array(view(j.components[b],inds...))
    v = Array(view(j.components[c],inds...))
    positions = [Point2f(a,b) for a in x,b in y]
    vectors = map(Vec2f,u,v)
    labels = ("x (bohr)","y (bohr)","z (bohr)")
    fig = Figure()
    ax = Axis(fig[1,1];xlabel=labels[b],ylabel=labels[c],aspect=DataAspect())
    if !isnothing(circulation_axis)
        signed = Array(view(azimuthal_current(j,circulation_axis;center),inds...))
        limit = maximum(abs,signed)
        limit = iszero(limit) ? one(limit) : limit
        hm = heatmap!(ax,x,y,signed;colormap=:balance,colorrange=(-limit,limit))
        Colorbar(fig[1,2],hm;label="Signed azimuthal component")
    end
    arrows2d!(ax,vec(positions),vec(vectors);lengthscale=glyphscale,color=:black)
    return fig,ax
end

function plot_current_3d(j::CurrentField;stride=3,glyphscale=nothing)
    stride > 0 || throw(ArgumentError("stride must be positive"))
    grid = j.grid
    coords = Tuple(grid.r) ./ HKQM.QuantumSystem.coulomb_scale(grid,eltype(grid.weights))
    inds = map(c -> 1:stride:length(c),coords)
    x,y,z = map(getindex,coords,inds)
    positions = [Point3f(a,b,c) for a in x,b in y,c in z]
    u,v,w = map(a -> Array(view(a,inds...)),j.components)
    vectors = map(Vec3f,u,v,w)
    if isnothing(glyphscale)
        largest = maximum(norm,vectors)
        box = minimum(c -> last(c)-first(c),coords)
        glyphscale = iszero(largest) ? 1 : box/(10largest)
    end
    fig = Figure()
    ax = Axis3(fig[1,1];xlabel="x (bohr)",ylabel="y (bohr)",zlabel="z (bohr)")
    arrows3d!(ax,vec(positions),vec(vectors);lengthscale=glyphscale)
    return fig,ax
end
