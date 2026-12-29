const ATOMIC_CURRENT = 1u"e_au" * 1u"ħ_au" / (1u"me_au" * (1u"bohr")^4)

"""
    CurrentField(grid, (jx,jy,jz); scale=ATOMIC_CURRENT)

A Cartesian vector field with the grid's nodal shape and backend. Multiply
numerical components by `scale` for physical units. By default coefficients
are electronic charge current density in atomic units.
"""
struct CurrentField{G,C,U}
    grid::G
    components::C
    scale::U
    function CurrentField(grid,components::NTuple{3,AbstractArray};scale=ATOMIC_CURRENT)
        require_lobatto(grid)
        for v in components
            size(v) == size(grid) || throw(DimensionMismatch("current component shape"))
            eltype(v) <: Real || throw(ArgumentError("current components must be real"))
            check_backend(grid.weights,v)
        end
        return new{typeof(grid),typeof(components),typeof(scale)}(grid,components,scale)
    end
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
`:diamagnetic` or `:total`. An orbital index selects a single occupied
contribution. Defaults are one electron for a single state or eigensolve
result and two electrons per orbital for a restricted block/result.
"""
function current_density(h::MagneticHamiltonian,input;
                         component=:total,orbital=nothing,occupation=nothing)
    component in (:total,:paramagnetic,:diamagnetic) ||
        throw(ArgumentError("unknown current component"))
    states,default = current_states(input)
    isnothing(orbital) || (states = (states[orbital],))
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
    return CurrentField(grid,field)
end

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
                        zip(fields,weights)),3);scale=base.scale)
end

function current_axes(grid)
    s = coulomb_scale(grid,eltype(grid.weights))
    return ntuple(d -> reshape(on_storage(grid.weights,grid.r[d] ./ s),
                               ntuple(i -> i == d ? size(grid,d) : 1,3)),3)
end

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
function azimuthal_current(j::CurrentField,axis;center=(0,0,0))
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
    return numerator ./ ifelse.(iszero.(radius),one(eltype(radius)),radius)
end

"""
    current_flux(j, axis, face; elements=nothing, sign=1)

Integrate a rectangular union of native faces. `axis` is 1, 2 or 3 and
`face` numbers the element boundaries from the lower end (starting at 1).
`elements` selects two ranges on the transverse axes in increasing Cartesian
order, defaulting to their full extents. Returns physically scaled flux.
"""
function current_flux(j::CurrentField,axis::Integer,face::Integer;elements=nothing,sign=1)
    axis in 1:3 && sign in (-1,1) || throw(ArgumentError("invalid axis or normal sign"))
    grid = j.grid
    s = coulomb_scale(grid,eltype(grid.weights))
    ranges = map(element_ranges,grid.elements)
    boundaries = [first.(ranges[axis]);last(last(ranges[axis]))]
    at = boundaries[face]
    b,c = filter(!=(axis),(1,2,3))
    isnothing(elements) && (elements = (eachindex(ranges[b]),eachindex(ranges[c])))
    length(elements) == 2 && all(r -> r isa AbstractUnitRange && !isempty(r),elements) ||
        throw(ArgumentError("transverse element selections must be nonempty contiguous ranges"))
    total = zero(eltype(j.components[axis]))
    for k in elements[2],i in elements[1]
        inds = ntuple(d -> d == axis ? at : d == b ? ranges[b][i] : ranges[c][k],3)
        u = on_storage(grid.weights,get_weight(grid.elements[b].elements[i]))
        v = on_storage(grid.weights,get_weight(grid.elements[c].elements[k]))
        total += sum(view(j.components[axis],inds...) .* u .* reshape(v,1,:))
    end
    return sign*total/s^2 * j.scale * (1u"bohr")^2
end
