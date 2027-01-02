const ATOMIC_CURRENT = 1u"e_au" * 1u"ħ_au" / (1u"me_au" * (1u"bohr")^4)

"""
    CurrentField(grid, (jx,jy,jz); scale=ATOMIC_CURRENT)

A Cartesian vector field with the grid's nodal shape and backend. Multiply
numerical components by `scale` for physical units. By default coefficients
are electronic charge current density in atomic units.
"""
struct CurrentField{G,C,U,M} <: AbstractVectorField
    grid::G
    components::C
    scale::U
    metadata::M
    function CurrentField(grid,components::NTuple{3,AbstractArray};scale=ATOMIC_CURRENT,metadata::NamedTuple=(;))
        require_lobatto(grid)
        for v in components
            size(v) == size(grid) || throw(DimensionMismatch("current component shape"))
            eltype(v) <: Real || throw(ArgumentError("current components must be real"))
            check_backend(grid.weights,v)
        end
        scale isa Number && isreal(scale) && isfinite(scale) && !iszero(scale) ||
            throw(ArgumentError("current scale must be finite, real and nonzero"))
        return new{typeof(grid),typeof(components),typeof(scale),typeof(metadata)}(grid,components,scale,metadata)
    end
end

get_elementgrid(j::CurrentField) = j.grid
get_values(j::CurrentField) = j.components
Unitful.unit(j::CurrentField) = unit(j.scale)
Base.getindex(j::CurrentField,i::Integer) =
    ScalarField(j.grid,ustrip(j.scale) .* j.components[i];unit=unit(j))

function CurrentField(grid::ElementGridArray,j::CurrentField)
    values = map(v -> transfer_coefficients(grid,j.grid,v),j.components)
    return CurrentField(grid,values;scale=j.scale,metadata=j.metadata)
end

function Base.show(io::IO,j::CurrentField)
    print(io,"CurrentField(",join(size(j)," × "),"; ",eltype(j),", scale ",j.scale,")")
end
function Base.show(io::IO,::MIME"text/plain",j::CurrentField)
    show(io,j)
    isempty(j.metadata) || print(io,"\n  ",j.metadata)
end

function current_states(states::QuantumState)
    return (states,),1
end
current_states(r::EigensolveResult) = r.states,1
current_states(r::Union{RHFResult,DFTResult}) = r.occupied,2
current_states(states) = states,2

"""
    current_density(h, orbitals; component=:total, orbital=nothing, occupation=nothing)

Project charge current onto the active nodal basis. Select `:paramagnetic`,
`:diamagnetic` or `:total`. Supply an orbital index or a collection of distinct indices to select
occupied contributions. Defaults are one electron for a single state or eigensolve
result and two electrons per orbital for a restricted block/result.
"""
function current_density(h::MagneticHamiltonian,input;
                         component=:total,orbital=nothing,occupation=nothing)
    component in (:total,:paramagnetic,:diamagnetic) ||
        throw(ArgumentError("unknown current component"))
    states,default = current_states(input)
    selection = current_orbitals(orbital,length(states))
    isnothing(selection) || (states = map(i -> states[i],selection))
    grid = h.grid
    xc_states(states,grid)
    T = promote_type(xc_orbital_type(grid,states),magnetic_type(h))
    R = typeof(real(zero(T)))
    f = isnothing(occupation) ? default : occupation
    f isa Real && isfinite(f) && f >= 0 || throw(ArgumentError("invalid orbital occupation"))
    m = R(ustrip(u"me_au",h.T.m))
    p = R(f*h.charge) / m * h.plan.scale^3
    a = -R(f*h.charge^2) / m * h.plan.scale^3
    lane = xc_buffers(h.plan,grid.weights,T)
    # Back-projection reuses the complex element buffers. The physical
    # fields themselves are real, including their ForwardDiff tangents.
    load = fill!(similar(grid.weights,T),zero(T))
    scratch = grid.mass_matrix === :exact ? similar(load) : nothing
    field = ntuple(3) do d
        fill!(load,zero(T))
        for index in CartesianIndices(h.cells)
            cell = xc_cell(h.plan,index)
            A = h.cells[index].a[d]
            values = local_buffer(lane.values,cell.q...)
            deriv = local_buffer(lane.field,cell.q...)
            x,y,z = weight_views(cell.weights)
            for s in states
                src = view(s.psi,cell.inds...)
                interpolate_element!(values,src,cell.Q,lane)
                if component === :diamagnetic
                    deriv .= a .* abs2.(values) .* A
                else
                    interpolate_element!(deriv,src,cell.D[d],lane)
                    deriv .= p .* imag.(conj.(values) .* deriv)
                    component === :total && (deriv .+= a .* abs2.(values) .* A)
                end
                deriv .*= x .* y .* z
                xc_assemble!(load,deriv,cell.Q,cell.inds,lane)
            end
        end
        project_load!(load,grid;scratch)
        R.(real.(load))
    end
    meta = (; kind=:finite,component,orbitals=selection,occupation=f,
             direction=get(h.metadata,:B,nothing),origin=get(h.metadata,:origin,nothing))
    return CurrentField(grid,field;metadata=meta)
end

function current_orbitals(selection,n)
    isnothing(selection) && return nothing
    indices = selection isa Integer ? (selection,) : Tuple(selection)
    !isempty(indices) && all(i -> i isa Integer && !(i isa Bool) && 1 <= i <= n,indices) ||
        throw(ArgumentError("orbital selection must contain indices from 1 to $n"))
    allunique(indices) || throw(ArgumentError("orbital selection contains duplicates"))
    return indices
end

"""
    combine_currents(fields, weights)

Form a weighted sum of current fields with compatible grids and scales.
"""
function combine_currents(fields,weights)
    fields,weights = Tuple(fields),Tuple(weights)
    length(fields) == length(weights) && !isempty(fields) ||
        throw(ArgumentError("provide equally many fields and weights"))
    base = first(fields)
    for f in fields
        check_grid(base.grid,f.grid)
        base.scale == f.scale || throw(ArgumentError("incompatible field scales"))
    end
    return CurrentField(base.grid,ntuple(d -> sum(w .* f.components[d] for (f,w) in
                        zip(fields,weights)),3);scale=base.scale,
                        metadata=combined_metadata(fields,weights))
end

function combined_metadata(fields,weights)
    all(f -> haskey(f.metadata,:direction) && !isnothing(f.metadata.direction),fields) || return (;)
    first_meta = first(fields).metadata
    kind = get(first_meta,:kind,nothing)
    all(f -> get(f.metadata,:kind,nothing) === kind,fields) || return (;)
    direction = if kind === :response
        ntuple(i -> sum(w*f.metadata.direction[i] for (f,w) in zip(fields,weights)),3)
    elseif all(f -> f.metadata.direction == first_meta.direction,fields)
        first_meta.direction
    else
        return (;)
    end
    return merge(first_meta,(;direction,component=:combined,orbitals=nothing))
end

function current_axes(grid)
    s = coulomb_scale(grid,eltype(grid.weights))
    return ntuple(d -> reshape(on_storage(grid.weights,grid.r[d] ./ s),
                               ntuple(i -> i == d ? size(grid,d) : 1,3)),3)
end

"""
Return the Euclidean magnitude at each node in numerical field coefficients.
Multiply by the field scale to obtain physical values.
"""
current_magnitude(j::CurrentField) = sqrt.(sum(abs2.(v) for v in j.components))

"""
    current_divergence(j)

Nodal divergence in numerical field units per bohr. At shared nodes the
existing nodal derivative averages incident element traces.
"""
function current_divergence(j::CurrentField)
    grid = j.grid
    T = float(promote_type(eltype(grid.weights),map(eltype,j.components)...))
    out,term = ntuple(_ -> similar(grid.weights,T),2)
    s = coulomb_scale(grid,eltype(grid.weights))
    contract_x!(out,j.components[1],get_derivative_matrix(grid,1))
    for (d,contract!) in ((2,contract_y!),(3,contract_z!))
        contract!(term,j.components[d],get_derivative_matrix(grid,d))
        out .+= term
    end
    return out .* s
end

"""
    current_continuity(current)

Return the metric L² norm and maximum absolute nodal divergence. Multiply
`l2` and `maximum` by `l2_scale` and `maximum_scale` for physical units.
"""
function current_continuity(j::CurrentField)
    f = current_divergence(j)
    s = coulomb_scale(j.grid,eltype(j.grid.weights))
    return (; l2=sqrt(real(metric_dot(j.grid,f,f))/s^3),
            maximum=maximum(abs,f),l2_scale=j.scale*sqrt(1u"bohr"),
            maximum_scale=j.scale / 1u"bohr")
end

"""
    orbital_magnetic_moment(j; origin=(0,0,0))

Physical moment, or derivative of moment for a susceptibility field. The
origin is specified in bohr or equivalent Unitful lengths.
"""
function orbital_magnetic_moment(j::CurrentField;origin=(0,0,0))
    grid = j.grid
    s = coulomb_scale(grid,eltype(grid.weights))
    x = current_axes(grid)
    o = magnetic_vector(origin,1u"bohr")
    factor = j.scale * (1u"bohr")^4 / (2s^3)
    T = float(promote_type(eltype(grid.weights),map(eltype,j.components)...))
    work = similar(grid.weights,T)
    scratch = tensor_scratch(work,T)
    return ntuple(3) do d
        i,k = mod1(d+1,3),mod1(d+2,3)
        metric_action!(work,grid,j.components[k],scratch)
        m1 = sum((x[i] .- o[i]) .* work)
        metric_action!(work,grid,j.components[i],scratch)
        m2 = sum((x[k] .- o[k]) .* work)
        (m1-m2)*factor
    end
end

"""
    azimuthal_current(j, axis; center=(0,0,0))

Signed component along the right-handed azimuth about `axis`. Positive
values describe charge circulation along the right-hand rule about that
axis (locally paratropic for a parallel perturbation), negative values
describe locally diatropic circulation. The component is zero on the axis.
"""
function azimuthal_current(j::CurrentField,axis=nothing;center=(0,0,0))
    axis = isnothing(axis) ? get(j.metadata,:direction,nothing) : axis
    isnothing(axis) && throw(ArgumentError("provide a circulation axis for this current field"))
    e = magnetic_vector(axis,1)
    n = sqrt(sum(abs2,e))
    n > 0 && isfinite(n) || throw(ArgumentError("axis must be finite and nonzero"))
    x = current_axes(j.grid)
    o = magnetic_vector(center,1u"bohr")
    a,b,c = (x[d] .- o[d] for d in 1:3)
    ex,ey,ez = e ./ n
    vx,vy,vz = ey .* c .- ez .* b, ez .* a .- ex .* c, ex .* b .- ey .* a
    jx,jy,jz = j.components
    radius = sqrt.(abs2.(vx) .+ abs2.(vy) .+ abs2.(vz))
    numerator = vx .* jx .+ vy .* jy .+ vz .* jz
    values = ustrip(j.scale) .* numerator ./ ifelse.(iszero.(radius),one(eltype(radius)),radius)
    return ScalarField(j.grid,values;unit=unit(j))
end

"""
    split_circulation(current; axis=nothing, center=(0, 0, 0))

Return the signed negative and positive parts of the local azimuthal
current, in that order. The default axis is taken from field metadata.
"""
function split_circulation(j::CurrentField;axis=nothing,center=(0,0,0))
    field = azimuthal_current(j,axis;center)
    return map(v -> min(v,zero(v)),field),map(v -> max(v,zero(v)),field)
end

"""
    current_flux(j, axis, face; elements=nothing, sign=1)

Integrate a rectangular union of native faces. `axis` is 1, 2 or 3 and
`face` numbers the element boundaries from the lower end (starting at 1).
`elements` selects two ranges on the transverse axes in increasing Cartesian
order, defaulting to their full extents. Returns physically scaled flux.
"""
function current_flux(j::CurrentField,axis::Integer,face::Integer;elements=nothing,sign=1,component=:net)
    component in (:net,:positive,:negative) || throw(ArgumentError("unknown flux component $component"))
    axis in 1:3 && sign in (-1,1) || throw(ArgumentError("invalid axis or normal sign"))
    grid = j.grid
    s = coulomb_scale(grid,eltype(grid.weights))
    ranges = map(element_ranges,grid.elements)
    boundaries = [first.(ranges[axis]);last(last(ranges[axis]))]
    checkbounds(Bool,boundaries,face) || throw(ArgumentError("face index is outside the grid"))
    at = boundaries[face]
    b,c = filter(!=(axis),(1,2,3))
    isnothing(elements) && (elements = (eachindex(ranges[b]),eachindex(ranges[c])))
    length(elements) == 2 && all(r -> r isa AbstractUnitRange && !isempty(r),elements) ||
        throw(ArgumentError("transverse element selections must be nonempty contiguous ranges"))
    all(in(eachindex(ranges[b])),elements[1]) && all(in(eachindex(ranges[c])),elements[2]) ||
        throw(ArgumentError("transverse element selections are outside the grid"))
    select(x) = component === :net ? x : component === :positive ? max(x,zero(x)) : min(x,zero(x))
    total = zero(eltype(j.components[axis]))
    orientation = sign * Base.sign(ustrip(j.scale))
    for k in elements[2],i in elements[1]
        inds = ntuple(d -> d == axis ? at : d == b ? ranges[b][i] : ranges[c][k],3)
        u = on_storage(grid.weights,get_weight(grid.elements[b].elements[i]))
        v = on_storage(grid.weights,get_weight(grid.elements[c].elements[k]))
        normal = orientation .* view(j.components[axis],inds...)
        total += sum(select.(normal) .* u .* reshape(v,1,:))
    end
    return total/s^2 * abs(j.scale) * (1u"bohr")^2
end

function coordinate_in_grid(grid,value)
    value isa Unitful.Length && return ustrip(unit(grid) == NoUnits ? u"bohr" : unit(grid),value)
    value isa Real || throw(ArgumentError("provide a numeric or Unitful length"))
    return value
end

function boundary_index(grid,axis,value)
    native = coordinate_in_grid(grid,value)
    isfinite(native) || throw(ArgumentError("face coordinates must be finite"))
    basis = grid.elements[axis]
    u = unit(grid)
    bounds = [ustrip(u,first(element_bounds(first(basis.elements))));
              [ustrip(u,last(element_bounds(e))) for e in basis.elements]]
    span = last(bounds) - first(bounds)
    # Near the origin use the axis extent for scale. Limit matching to a
    # fraction of the narrowest cell to keep individual faces distinguishable.
    tolerance = min(16eps(eltype(grid.weights))*max(span,maximum(abs,bounds)), minimum(diff(bounds))/4)
    index = findfirst(x -> abs(x-native) <= tolerance,bounds)
    isnothing(index) && throw(ArgumentError("coordinate $value does not coincide with an element face on axis $axis"))
    return index
end

"""
    current_flux(j; axis, position, ranges=nothing, sign=1, component=:net)

Integrate on an existing element face. Numeric lengths are in the grid's
native coordinates. Unitful lengths are converted to that unit. Transverse
ranges must also terminate at element boundaries, in Cartesian order with
the normal axis omitted. The normal points in the positive axis direction
for `sign=1`. Use `sign=-1` to reverse it. Set `component=:positive` or
`:negative` to integrate the corresponding signed normal samples.
"""
function current_flux(j::CurrentField;axis,position,ranges=nothing,kwargs...)
    d = axis isa Symbol ? findfirst(==(axis),(:x,:y,:z)) : axis
    d isa Integer && d in 1:3 || throw(ArgumentError("axis must be :x, :y, :z or 1–3"))
    face = boundary_index(j.grid,d,position)
    elements = if isnothing(ranges)
        nothing
    else
        length(ranges) == 2 || throw(ArgumentError("provide two transverse bounds"))
        map(filter(!=(d),(1,2,3)),Tuple(ranges)) do transverse,bounds
            length(bounds) == 2 || throw(ArgumentError("each transverse range needs two endpoints"))
            lo,hi = map(v -> boundary_index(j.grid,transverse,v),Tuple(bounds))
            lo < hi || throw(ArgumentError("transverse bounds must be increasing"))
            lo:hi-1
        end
    end
    return current_flux(j,d,face;elements,kwargs...)
end
