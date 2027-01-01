const ATOMIC_VECTOR_POTENTIAL = 1u"ħ_au" / (1u"e_au" * 1u"bohr")
const ATOMIC_MAGNETIC_FIELD = ATOMIC_VECTOR_POTENTIAL / 1u"bohr"

magnetic_atomic(x::Real, scale) = x
function magnetic_atomic(x::Unitful.AbstractQuantity, scale)
    raw = ustrip(x)
    raw isa Real || throw(ArgumentError("magnetic inputs must be real"))
    T = typeof(float(raw))
    return T(ustrip(unit(scale),x)) / T(ustrip(scale))
end
magnetic_atomic(x, scale) = throw(ArgumentError("magnetic inputs must be real"))
function magnetic_vector(x,scale)
    v = Tuple(magnetic_atomic(a,scale) for a in x)
    length(v) == 3 || throw(ArgumentError("provide three Cartesian components"))
    return v
end

"""
    uniform_vector_potential(B; origin=(0,0,0))

Return a callable `A(x,y,z)` in atomic units. Coordinates and numeric
origins are in bohr, numeric `B` is in atomic units of magnetic field.
Equivalent Unitful inputs are accepted for `B` and `origin`.
"""
function uniform_vector_potential(B; origin=(0,0,0))
    bx,by,bz = magnetic_vector(B,ATOMIC_MAGNETIC_FIELD)
    ox,oy,oz = magnetic_vector(origin,1u"bohr")
    all(isfinite,(bx,by,bz,ox,oy,oz)) || throw(ArgumentError("nonfinite field or origin"))
    return (x,y,z) -> ((by*(z-oz)-bz*(y-oy))/2,
                       (bz*(x-ox)-bx*(z-oz))/2,
                       (bx*(y-oy)-by*(x-ox))/2)
end

"""
    MagneticHamiltonian(h, grid, A; charge=-1u"e_au", quadrature=nothing)
    MagneticHamiltonian(h, grid; magnetic_field, origin=(0, 0, 0), kwargs...)

Add minimal coupling to `h::HamiltonOperator`. The real vector potential
is either callable at three bohr coordinates or a tuple of three nodal
arrays or scalar fields on the grid backend. Numeric components are in atomic units
(ℏ/(e a₀)). Unitful callables can return T⋅m or equivalent quantities.
The uniform-field form uses the symmetric gauge about `origin` (numeric
coordinates in bohr). Supply `magnetic_field` in atomic units or as a
three-component Unitful field. The field is frozen at construction.
Exact mass uses local Gauss–Legendre
quadrature and lumped mass uses the element Lobatto nodes. Both assemble the
symmetric weak form for p−qA.
"""
struct MagneticHamiltonian{K,V,G,P,C,Q,R,M} <: AbstractHamiltonOperator
    T::K
    V::V
    grid::G
    plan::P
    cells::C
    charge::Q
    coefficient_type::Type{R}
    metadata::M
end

Unitful.unit(h::MagneticHamiltonian) = unit(h.T)
get_elementgrid(h::MagneticHamiltonian) = h.grid
Base.adjoint(h::MagneticHamiltonian) =
    MagneticHamiltonian(h.T,adjoint(potential_operator(h.V)),h.grid,h.plan,h.cells,h.charge,h.coefficient_type,h.metadata)

const LocalHamiltonian = Union{HamiltonOperator,MagneticHamiltonian}

function magnetic_rules(grid,quadrature)
    grid.mass_matrix === :exact && return xc_rules(grid,quadrature)
    isnothing(quadrature) || throw(ArgumentError("lumped magnetic projection uses Lobatto quadrature"))
    scale = coulomb_scale(grid,eltype(grid.weights))
    rules = map(Tuple(grid.elements)) do axis
        map(axis.elements,element_ranges(axis)) do element,inds
            T = eltype(axis)
            (; inds,Q=Matrix{T}(I,length(inds),length(inds)),nodes=collect(element),
               D=get_derivative_matrix(element).*scale,weights=get_weight(element))
        end
    end
    return (; rules=on_cpu(grid.weights) ? rules : device_rules(rules,grid.weights),scale)
end

function magnetic_samples(A,grid,plan)
    A isa VectorField && (A = A.components)
    if A isa Tuple && length(A) == 3 && all(v -> v isa Union{AbstractArray,ScalarField},A)
        fields = map(A) do component
            if component isa ScalarField
                check_grid(grid,get_elementgrid(component))
                v = component.vals
                factor = unit(component) == NoUnits ? 1 :
                    magnetic_atomic(eltype(grid.weights)(1)*unit(component),ATOMIC_VECTOR_POTENTIAL)
            else
                v = component
                factor = 1
            end
            size(v) == size(grid) || throw(DimensionMismatch("vector potential component shape"))
            check_backend(grid.weights,v)
            # Check element units and realness before dispatching device work.
            magnetic_atomic(zero(eltype(v)),ATOMIC_VECTOR_POTENTIAL)
            return factor .* magnetic_atomic.(v,Ref(ATOMIC_VECTOR_POTENTIAL))
        end
        T = float(promote_type(eltype(grid.weights),map(eltype,fields)...))
        lane = xc_buffers(plan,grid.weights,T)
        return map(CartesianIndices(map(length,plan.rules))) do index
            cell = xc_cell(plan,index)
            map(fields) do v
                values = similar(grid.weights,T,cell.q)
                interpolate_element!(values,view(v,cell.inds...),cell.Q,lane)
            end
        end
    end
    xyz = map(r -> first(first(r).nodes)/plan.scale,plan.rules)
    applicable(A,xyz...) || throw(ArgumentError("provide a callable or three nodal arrays"))
    return map(CartesianIndices(map(length,plan.rules))) do index
        x,y,z = map((r,i) -> r[i].nodes ./ plan.scale,plan.rules,Tuple(index))
        values = [magnetic_vector(A(a,b,c),ATOMIC_VECTOR_POTENTIAL) for a in x,b in y,c in z]
        ntuple(3) do d
            v = map(a -> a[d],values)
            if !isconcretetype(eltype(v))
                T = mapreduce(typeof,promote_type,v)
                v = T.(v)
            end
            on_storage(grid.weights,v)
        end
    end
end

function MagneticHamiltonian(h::HamiltonOperator,grid;magnetic_field,origin=(0,0,0),kwargs...)
    B = magnetic_vector(magnetic_field,ATOMIC_MAGNETIC_FIELD)
    o = magnetic_vector(origin,1u"bohr")
    return MagneticHamiltonian(h,grid,uniform_vector_potential(B;origin=o);metadata=(;B,origin=o),kwargs...)
end

function MagneticHamiltonian(h::HamiltonOperator,grid,A;charge=-1u"e_au",quadrature=nothing,metadata=(;))
    require_lobatto(grid)
    R = eltype(grid.weights)
    q = R(magnetic_atomic(charge,1u"e_au"))
    isfinite(q) || throw(ArgumentError("particle charge must be finite"))
    plan = magnetic_rules(grid,quadrature)
    samples = magnetic_samples(A,grid,plan)
    m = R(ustrip(u"me_au",h.T.m))
    cells = map(CartesianIndices(samples)) do index
        a = samples[index]
        all(v -> all(isfinite,v),a) || throw(ArgumentError("nonfinite vector potential"))
        x,y,z = weight_views(xc_cell(plan,index).weights)
        w = x .* y .* z
        linear = map(v -> (im*q/(2m)) .* w .* v,a)
        quadratic = (q^2/(2m)) .* w .* (abs2.(a[1]) .+ abs2.(a[2]) .+ abs2.(a[3]))
        (; a,linear,quadratic)
    end
    coefficient_type = mapreduce(c -> promote_type(map(eltype,c.linear)...,
                                                   eltype(c.quadratic)),promote_type,cells)
    return MagneticHamiltonian(h.T,h.V,grid,plan,cells,q,coefficient_type,merge(metadata,(;quadrature)))
end

magnetic_type(h) = Bool
magnetic_type(h::MagneticHamiltonian) = h.coefficient_type

magnetic_workspace(h,prototype,T) = nothing
function magnetic_workspace(h::MagneticHamiltonian,prototype,T)
    lane = xc_buffers(h.plan,prototype,T)
    return (; lane,derivative=similar(lane.values),term=similar(lane.values))
end

function magnetic_action!(out,h::MagneticHamiltonian,grid,src,ws,scratch)
    check_grid(h.grid,grid)
    (; lane,derivative,term) = ws
    fill!(out,zero(eltype(out)))
    for index in CartesianIndices(h.cells)
        cell = xc_cell(h.plan,index)
        (; linear,quadratic) = h.cells[index]
        source = view(src,cell.inds...)
        values = interpolate_element!(local_buffer(lane.values,cell.q...),source,cell.Q,lane)
        load = local_buffer(term,cell.q...)
        dvalues = local_buffer(derivative,cell.q...)
        load .= quadratic .* values
        for d in 1:3
            interpolate_element!(dvalues,source,cell.D[d],lane)
            load .+= linear[d] .* dvalues
        end
        xc_assemble!(out,load,cell.Q,cell.inds,lane)
        for d in 1:3
            load .= conj.(linear[d]) .* values
            xc_assemble!(out,load,cell.D[d],cell.inds,lane)
        end
    end
    return project_load!(out,grid;scratch)
end

function (h::MagneticHamiltonian)(s::QuantumState)
    grid = get_elementgrid(s)
    check_grid(h.grid,grid)
    V = potential_operator(h.V)
    T = one_electron_type(h,grid,s.psi,V)
    work = solver_workspace(s.psi,T,h)
    ws = solver_potential_workspace(V,grid,work)
    out = solver_action!(work,h,grid,s.psi,V,h.T,ws)
    scale = typeof(real(zero(T)))(ustrip(unit(h),1u"hartree"))
    out .*= scale
    return QuantumState(grid,out,unit(s)*unit(h))
end
