"""
Base type for regularized nuclear attraction models. Custom subtypes can
implement `resolve_radial` and `radial_energy`.
"""
abstract type NuclearModel end
abstract type AtomicLocalField end

# Keep the magnitude's precision when converting a Unitful length.
bohr_value(x::Real) = float(x)
bohr_value(x::Unitful.Length) = typeof(float(ustrip(x)))(ustrip(u"bohr",x))
function bohr_center(center; unitful=false)
    length(center) == 3 || throw(ArgumentError("a center needs three coordinates"))
    allowed = unitful ? Unitful.Length : Union{Real,Unitful.Length}
    all(x -> x isa allowed,center) ||
        throw(ArgumentError("expected finite Cartesian lengths$(unitful ? " with units" : " in bohr or with units")"))
    xyz = promote(map(bohr_value,Tuple(center))...)
    all(isfinite,xyz) || throw(ArgumentError("center coordinates must be finite"))
    return xyz
end

function positive_parameter(x, name)
    x isa Real && isfinite(x) && x > 0 ||
        throw(ArgumentError("$name must be real, positive and finite"))
    return float(x)
end

"""
    Harrison(; c)
    Harrison(; accuracy)

Harrison electron attraction with width `c` in bohr (or a Unitful length),
or with a per-nucleus empirical smoothing scale `accuracy` in hartree.
"""
struct Harrison{C,E} <: NuclearModel
    c::C
    accuracy::E
    function Harrison(; c=nothing,accuracy=nothing)
        isnothing(c) != isnothing(accuracy) ||
            throw(ArgumentError("provide exactly one Harrison parameter: c or per-nucleus accuracy"))
        width = isnothing(c) ? nothing : positive_parameter(bohr_value(c),"Harrison width")
        energy = accuracy isa Unitful.Energy ? ustrip(u"hartree",accuracy) : accuracy
        target = isnothing(energy) ? nothing : positive_parameter(energy,"Harrison accuracy")
        return new{typeof(width),typeof(target)}(width,target)
    end
end

"""
    Gygi(; a, rtol=nothing, maxiter=256)

Gygi analytic norm-conserving attraction. The dimensionless sharpness
`a` is supported from 1/8 to 10⁴. Solve for the signed-log coefficient
when resolving the model; `rtol` controls relative root accuracy.
"""
struct Gygi{T} <: NuclearModel
    a::T
    rtol::T
    maxiter::Int
    function Gygi(; a,rtol=nothing,maxiter::Int=256)
        sharpness = positive_parameter(a,"Gygi a")
        T = typeof(sharpness)
        T(1)/8 <= sharpness <= T(10_000) ||
            throw(ArgumentError("supported Gygi a is in [1/8, 10000]"))
        tol = isnothing(rtol) ? 16eps(T) : T(positive_parameter(rtol,"Gygi rtol"))
        4eps(T) <= tol < T(1)/100 ||
            throw(ArgumentError("Gygi rtol must be between 4eps(a) and 0.01"))
        maxiter > 0 || throw(ArgumentError("Gygi maxiter must be positive"))
        return new{T}(sharpness,tol,maxiter)
    end
end

"""
    GaussianNucleus(; c)

Gaussian-smoothed nuclear attraction with density proportional to
`exp(-r²/c²)`. Supply `c` in bohr or as a Unitful length.
"""
struct GaussianNucleus{T} <: NuclearModel
    c::T
    function GaussianNucleus(; c)
        width = positive_parameter(bohr_value(c),"Gaussian width")
        return new{typeof(width)}(width)
    end
end

struct HarrisonRadial{T}
    c::T
end
struct GaussianRadial{T}
    c::T
end
struct GygiRadial{T}
    a::T
    b::T
    B::T
end

const HARRISON_FACTOR = 435//100_000
"""
    resolve_radial(model, Z, cache)

Resolve the radial parameters for nuclear charge `Z`. The mutable cache
allows reuse of parameters across nuclei in one geometry.
"""
function resolve_radial(model::Harrison, Z, cache)
    c = model.c
    if isnothing(c)
        e = model.accuracy
        c = cbrt(e/(oftype(e,HARRISON_FACTOR)*oftype(e,Z)^5))
    end
    return HarrisonRadial(positive_parameter(c,"resolved Harrison width"))
end
resolve_radial(model::GaussianNucleus, Z, cache) = GaussianRadial(model.c)

function gygi_coefficient(model::Gygi{T}) where T
    a, tol = model.a, model.rtol
    order = max(7,cld(precision(a),8))
    # t = a*x and β = a*b. Drop the positive common factor 4/a³
    # from the difference between the smooth and Coulomb norms.
    points = (zero(T),one(T),T(4),T(Inf))
    relative_exponent(t,β) = 2*(t*erfc(t)+β*exp(-t*t))/a
    weight(t) = t^2*exp(-2t/a)
    function residual(β)
        integrand(t) = weight(t)*expm1(relative_exponent(t,β))
        atol = tol*min(a^2,one(T))/(T(128)*(one(T)+a))
        f, err = quadgk(integrand,points...;atol,rtol=tol/4,order)
        isfinite(f) && isfinite(err) ||
            throw(ArgumentError("nonfinite Gygi normalization integral for a=$a"))
        return f,err
    end
    function derivative(β)
        integrand(t) = weight(t)*exp(relative_exponent(t,β)-t*t)*(2/a)
        return first(quadgk(integrand,points...;rtol=cbrt(eps(T)),order))
    end
    lo, hi = -one(T),zero(T)
    flo, elo = residual(lo)
    fhi, ehi = residual(hi)
    flo < -elo && fhi > ehi ||
        throw(ArgumentError("could not bracket Gygi normalization for a=$a"))
    β = (lo+hi)/2
    for _ in 1:model.maxiter
        f,err = residual(β)
        δ = tol*abs(β)
        if abs(f) <= err
            # Verify the local bracket when numerical integration cannot
            # certify the sign at the trial point.
            left, el = residual(β-δ)
            right, er = residual(β+δ)
            left < -el && right > er && return β/a
            break
        end
        if f < 0
            lo = β
        else
            hi = β
        end
        hi-lo <= 2δ && return (lo+hi)/(2a)
        newton = β-f/derivative(β)
        β = lo < newton < hi ? newton : (lo+hi)/2
    end
    throw(ArgumentError("Gygi normalization did not resolve the root for a=$a"))
end

function resolve_radial(model::Gygi, Z, cache)
    a = model.a
    key = (typeof(a),precision(a),a,model.rtol,model.maxiter)
    return get!(cache,key) do
        b = gygi_coefficient(model)
        GygiRadial(a,b,a*a*b + a/sqrt(oftype(a,π)))
    end
end

primal(x) = x
primal(x::ForwardDiff.Dual) = primal(ForwardDiff.value(x))
sqrtpi(x) = sqrt(oftype(x,π))

# Even expansion in s = x² also gives correct derivatives at x = 0.
function erf_over_x(s)
    if s <= 1//16
        total = term = one(s)
        k = 1
        tol = eps(one(primal(s)))
        # Retain terms through s² even at zero for higher spatial derivatives.
        while true
            term *= -s/k
            increment = term/(2k+1)
            total += increment
            k >= 2 && abs(primal(increment)) <= tol*abs(primal(total)) && break
            k += 1
        end
        return 2total/sqrtpi(s)
    end
    x = sqrt(s)
    return erf(x)/x
end

"""
    radial_energy(resolved_model, Z, r²)

Evaluate a resolved radial potential in hartree at squared radius `r²`
in bohr squared, using numeric charge `Z`.
"""
function radial_energy(model::HarrisonRadial,q,r²)
    c = model.c
    s = (r²/c)/c
    return -(q/c)*(erf_over_x(s)+(exp(-s)+16exp(-4s))/(3sqrtpi(s)))
end

function radial_energy(model::GaussianRadial,q,r²)
    c = model.c
    return -(q/c)*erf_over_x((r²/c)/c)
end

function radial_energy(model::GygiRadial,Z,r²)
    a,b,B = model.a,model.b,model.B
    x² = Z^2*r²
    t² = a^2*x²
    g = exp(-t²)
    iszero(primal(g)) && return -Z/sqrt(r²)
    hx = -a*erf_over_x(t²)-2B*g                     # h′(x)/x
    hxx = (-2a^2*b-4a/sqrtpi(t²)+4B*t²)*g           # h″(x)
    square_term = if t² <= one(t²)
        (x²*hx^2-1)/2
    else
        δ = erfc(sqrt(t²))-2B*sqrt(x²)*g
        δ*(δ/2-1)
    end
    return Z^2*(hx+hxx/2+square_term)
end

distance²(center,x,y,z) = abs2(x-center[1])+abs2(y-center[2])+abs2(z-center[3])

struct Nucleus{P,R}
    index::Int
    Z::Int
    center::P
    radial::R
end

struct NuclearPotential{A} <: AtomicLocalField
    nuclei::A
    NuclearPotential(nuclei::Tuple{Nucleus,Vararg{Nucleus}}) = new{typeof(nuclei)}(nuclei)
end

function nuclear_geometry(system::AbstractSystem)
    AtomsBase.n_dimensions(system) == 3 || throw(ArgumentError("an isolated system must be three-dimensional"))
    any(periodicity(system)) && throw(ArgumentError("periodic systems are unsupported"))
    length(system) == 0 && throw(ArgumentError("provide at least one physical nucleus"))
    geometry = map(1:length(system)) do i
        Z = atomic_number(system,i)
        Z isa Integer && !(Z isa Bool) && 1 <= Z <= 118 ||
            throw(ArgumentError("atom $i needs a physical atomic number (1–118), got $Z"))
        r = position(system,i)
        r isa Union{Tuple,AbstractVector} ||
            throw(ArgumentError("missing or invalid position for atom $i"))
        (; Z=Int(Z),center=bohr_center(r;unitful=true))
    end
    for i in eachindex(geometry), j in 1:i-1
        geometry[i].center == geometry[j].center &&
            throw(ArgumentError("physical nuclei $j and $i coincide"))
    end
    return geometry
end

"""
    NuclearPotential(system::AtomsBase.AbstractSystem, model; by_element, by_atom)

Resolve an isolated geometry to a callable electron-attraction field in
hartree. Call with three bohr coordinates or Unitful lengths. Overrides
are model specifications keyed by integer atomic number or 1-based atom
index. Atom overrides take precedence, then element overrides, then `model`.
"""
function NuclearPotential(system::AbstractSystem,model::NuclearModel;by_element=Dict(),by_atom=Dict())
    geometry = nuclear_geometry(system)
    for (overrides,allowed) in ((by_element,map(g -> g.Z,geometry)),(by_atom,eachindex(geometry)))
        all(k -> k isa Integer && !(k isa Bool) && k in allowed,keys(overrides)) ||
            throw(ArgumentError("potential overrides must identify a present element or atom"))
        all(v -> v isa NuclearModel,values(overrides)) ||
            throw(ArgumentError("potential overrides must be nuclear-model specifications"))
    end
    cache = Dict()
    return NuclearPotential(Tuple(map(eachindex(geometry)) do i
        Z,center = geometry[i]
        specification = get(by_atom,i,get(by_element,Z,model))
        Nucleus(i,Z,center,resolve_radial(specification,Z,cache))
    end))
end

(n::Nucleus)(x,y,z) = radial_energy(n.radial,n.Z,distance²(n.center,x,y,z))
(v::NuclearPotential)(x::Real,y::Real,z::Real) = sum(n -> n(x,y,z),v.nuclei)
(v::AtomicLocalField)(r) = v(r...)
(v::AtomicLocalField)(x::Unitful.Length,y::Unitful.Length,z::Unitful.Length) =
    v(bohr_value(x),bohr_value(y),bohr_value(z))

"""
    GaussianSource(center, q; c)
    GaussianSource(center, q; alpha)

Signed static electrostatic source. `q` is in elementary charge units,
`c` in bohr (or a Unitful length), and `alpha = 1/c²` in bohr⁻².
The callable gives electron potential energy in hartree for points in bohr
or Unitful lengths. Positive sources attract electrons.
"""
struct GaussianSource{P,Q,R} <: AtomicLocalField
    center::P
    q::Q
    radial::R
    function GaussianSource(center,q; c=nothing,alpha=nothing)
        q isa Real && isfinite(q) || throw(ArgumentError("source charge must be real and finite"))
        isnothing(c) != isnothing(alpha) || throw(ArgumentError("provide exactly one of c and alpha"))
        xyz = bohr_center(center)
        width = isnothing(c) ? inv(sqrt(positive_parameter(alpha,"Gaussian exponent"))) : bohr_value(c)
        radial = GaussianRadial(positive_parameter(width,"Gaussian width"))
        return new{typeof(xyz),typeof(q),typeof(radial)}(xyz,q,radial)
    end
end

(v::GaussianSource)(x::Real,y::Real,z::Real) = radial_energy(v.radial,v.q,distance²(v.center,x,y,z))
"""
    gaussian_charge_density(source, x, y, z)

Return the signed source density in elementary charges per bohr cubed.
Coordinates may be in bohr or Unitful lengths.
"""
function gaussian_charge_density(v::GaussianSource,x,y,z)
    c = v.radial.c
    s = (distance²(v.center,bohr_value(x),bohr_value(y),bohr_value(z))/c)/c
    return ((v.q/c)/c)/c*exp(-s)/sqrtpi(s)^3
end

"""
    gygi_orbital(nucleus, x, y, z)

Normalized analytic Gygi 1s orbital in bohr⁻³ᐟ² at Cartesian coordinates
in bohr or Unitful lengths. Select a resolved Gygi nucleus from `v.nuclei`.
"""
function gygi_orbital(n::Nucleus{P,<:GygiRadial},x,y,z) where P
    x² = n.Z^2*distance²(n.center,bohr_value(x),bohr_value(y),bohr_value(z))
    a,b = n.radial.a,n.radial.b
    t² = a^2*x²
    g = exp(-t²)
    h = iszero(primal(g)) ? -sqrt(x²) : -a*x²*erf_over_x(t²)+b*g
    Z = oftype(h,n.Z)
    return Z*sqrt(Z)*exp(h)/sqrtpi(h)
end

struct LocalFields{F}
    fields::F
end

"""
    local_fields(fields...)

Sum atomic fields and arbitrary real local callables. When passed to
`LocalPotential`, atomic fields receive bohr and other callables receive
stripped native grid coordinates. Other callables may return hartree
numbers or Unitful energies. Direct calls use bohr numbers.
"""
function local_fields(fields...)
    isempty(fields) && throw(ArgumentError("provide at least one local field"))
    return LocalFields(fields)
end
(f::LocalFields)(x,y,z) = sum(g -> potential_value(g(x,y,z),u"hartree"),f.fields)

struct GridLocalFields{F}
    field::F
end
(f::GridLocalFields)(x,y,z) = f.field(x,y,z)*u"hartree"

struct GridAtomicField{F,T}
    field::F
    to_bohr::T
end
(f::GridAtomicField)(x,y,z) = f.field(x*f.to_bohr,y*f.to_bohr,z*f.to_bohr)*u"hartree"

static_potential(::GridAtomicField) = true
static_potential(v::GridLocalFields) = all(static_potential,v.field.fields)

grid_potential(v::AtomicLocalField,grid) = bind_atomic_field(v,grid)

function bind_atomic_field(v,grid)
    u = unit(grid)
    T = eltype(grid.weights)
    scale = u == NoUnits ? one(T) : T(ustrip(u"bohr",one(T)*u))
    return GridAtomicField(v,scale)
end

function grid_potential(v::LocalFields,grid)
    return GridLocalFields(LocalFields(map(f -> grid_potential(f,grid),v.fields)))
end

# A stateless radial model can implement radial_energy directly. Models that
# resolve element-specific parameters can specialize resolve_radial.
resolve_radial(model::NuclearModel,Z,cache) = model

function Base.show(io::IO,v::NuclearPotential)
    print(io,"NuclearPotential(",length(v.nuclei)," nuclei, total charge ",
          sum(n -> n.Z,v.nuclei)," e; coordinates in bohr, energy in hartree)")
end

function Base.show(io::IO,::MIME"text/plain",v::NuclearPotential)
    show(io,v)
    for (i,n) in enumerate(v.nuclei)
        print(io,"\n  ",i,"  Z=",n.Z,"  ",n.center,"  ")
        show(io,n.radial)
    end
end

coordinate_callable(::Union{AtomicLocalField,LocalFields},u) =
    throw(ArgumentError("set coordinate_unit on ordinary callables; atomic fields use bohr"))
