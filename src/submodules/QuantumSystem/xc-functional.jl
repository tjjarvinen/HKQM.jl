const XC_STANDARD = (
    lda=(:lda_x,:lda_c_vwn),
    pbe=(:gga_x_pbe,:gga_c_pbe),
    blyp=(:gga_x_b88,:gga_c_lyp),
    bp86=(:gga_x_b88,:gga_c_p86),
    kt2=(:gga_xc_kt2,),
    pbe0=(:hyb_gga_xc_pbeh,),
    b3lyp=(:hyb_gga_xc_b3lyp,),
)

"""
    XCFunctional(identifier)
    XCFunctional(exchange, correlation)

Resolve an unpolarized Libxc functional or a semilocal exchange/correlation
pair. Named recipes include `:lda` (Slater + VWN5), `:pbe`, `:blyp`,
`:bp86`, `:kt2`, `:pbe0` and `:b3lyp` (Libxc's VWN-RPA variant).
Standard Libxc identifiers also work. See [`xc_metadata`](@ref).
"""
struct XCFunctional{F}
    _components::F
    _lock::ReentrantLock
    gradient::Bool
    exact_exchange::Float64

    function XCFunctional(identifier::Union{Symbol,AbstractString},
                          correlation::Union{Symbol,AbstractString,Nothing}=nothing)
        id = Symbol(lowercase(string(identifier)))
        ids = isnothing(correlation) ? get(XC_STANDARD,id,(id,)) :
              (id,Symbol(lowercase(string(correlation))))
        components = map(checked_libxc,ids)
        if length(components) == 2
            x,c = components
            x.kind === :exchange && c.kind === :correlation &&
                !any(Libxc.is_hybrid,components) ||
                throw(ArgumentError("provide a semilocal exchange identifier followed by a semilocal correlation identifier"))
        end
        fraction = sum(f -> something(f.exx_coefficient,0.0),components)
        isfinite(fraction) && 0 <= fraction <= 1 ||
            throw(ArgumentError("unsupported exact-exchange fraction for $ids"))
        new{typeof(components)}(components,ReentrantLock(),any(Libxc.is_gga,components),fraction)
    end
end

function checked_libxc(id)
    id in Libxc.available_functionals() ||
        throw(ArgumentError("unknown or unsupported Libxc functional $id; use its canonical identifier"))
    # These recipes require corrections outside Libxc's semilocal data.
    id in (:gga_xc_b97_d,:gga_xc_b97_3c) &&
        throw(ArgumentError("$id requires dispersion or other corrections outside Libxc"))
    f = Libxc.Functional(id;n_spin=1)
    :dim3 in f.flags && f.kind in (:exchange,:correlation,:exchange_correlation) ||
        throw(ArgumentError("$id must be a three-dimensional exchange/correlation functional"))
    Libxc.is_vv10(f) && throw(ArgumentError("$id requires nonlocal correlation"))
    f.family in (:lda,:gga,:hyb_gga) ||
        throw(ArgumentError("$id has unsupported family $(f.family); use LDA, GGA or global hybrid GGA"))
    # Older Libxc.jl versions miss the Yukawa CAM flag in is_range_separated.
    if Libxc.is_hybrid(f) && (!Libxc.is_global_hybrid(f) || :hym_camy in f.flags)
        throw(ArgumentError("$id requires range-separated exchange"))
    end
    check_xc_orders(f,0:1)
    return f
end

function check_xc_orders(f,orders)
    supported = Libxc.supported_derivatives(f)
    all(in(supported),orders) ||
        throw(ArgumentError("Libxc functional $(f.identifier) supports orders $supported; evaluation needs $orders"))
    return nothing
end

"""
    xc_metadata(functional)

Return canonical identifiers, families, kinds, derivative capabilities and
Libxc thresholds, versions and global exact-exchange fraction.
"""
function xc_metadata(xc::XCFunctional)
    components = map(xc._components) do f
        (; identifier=f.identifier,name=f.name,family=f.family,kind=f.kind,
           derivatives=Tuple(Libxc.supported_derivatives(f)),
           density_threshold=f.density_threshold,sigma_threshold=f.sigma_threshold,
           flags=Tuple(f.flags))
    end
    return (; components,exact_exchange=xc.exact_exchange,wrapper_version=pkgversion(Libxc),
            library_version=VersionNumber(unsafe_string(Libxc.xc_version_string())),backend_type=Float64)
end

const XC_FIELDS = ((:energy_density,),(:vrho,:vsigma),
    (:v2rho2,:v2rhosigma,:v2sigma2),(:v3rho3,:v3rho2sigma,:v3rhosigma2,:v3sigma3))

xc_depth(::Type) = 0
xc_depth(::Type{ForwardDiff.Dual{Tag,T,N}}) where {Tag,T,N} = 1+xc_depth(T)
xc_primal(x) = x
xc_primal(x::ForwardDiff.Dual) = xc_primal(ForwardDiff.value(x))
xc_atomic(x,units) = x
xc_atomic(x::Unitful.AbstractQuantity,units) = ustrip(units,x)

function xc_backend(xc,rho::Vector{R},sigma::Vector{R},orders) where {R<:Real}
    for f in xc._components
        check_xc_orders(f,orders)
    end
    r = rho isa Vector{Float64} ? rho : Float64.(rho)
    s = sigma isa Vector{Float64} ? sigma : Float64.(sigma)
    for (name,values) in ((:rho,r),(:sigma,s))
        all(x -> isfinite(x) && x >= 0,values) ||
            throw(DomainError(name,"XC inputs must be finite and nonnegative at the FP64 boundary"))
    end
    results = lock(xc._lock) do
        map(xc._components) do f
            args = Libxc.is_gga(f) ? (; sigma=s) : (;)
            Libxc.evaluate(f;rho=r,derivatives=orders,args...)
        end
    end
    function combine(name,includes_sigma=false)
        field = zeros(Float64,length(r))
        for (f,result) in zip(xc._components,results)
            includes_sigma && Libxc.is_lda(f) && continue
            haskey(result,name) ||
                throw(ArgumentError("Libxc functional $(f.identifier) did not return $name"))
            field .+= vec(result[name])
        end
        return field
    end
    zk = 0 in orders ? combine(:zk) : nothing
    fields = ntuple(4) do index
        index-1 in orders || return nothing
        index == 1 && return (R.(r .* zk),)
        return ntuple(j -> R.(combine(XC_FIELDS[index][j],j > 1)),index)
    end
    return fields,isnothing(zk) ? nothing : R.(zk)
end

# Field index j counts sigma partials plus one. An outer dual layer
# needs the neighboring rho and sigma derivatives from the inner layer.
function xc_partials(xc,rho::Vector{ForwardDiff.Dual{Tag,R,N}},
                     sigma::Vector{ForwardDiff.Dual{Tag,R,N}},orders) where {Tag,R,N}
    needed = sort!(union(orders,orders .+ 1))
    inner,zk = xc_partials(xc,ForwardDiff.value.(rho),ForwardDiff.value.(sigma),needed)
    fields = ntuple(4) do index
        index-1 in orders || return nothing
        ntuple(index) do j
            map(inner[index][j],inner[index+1][j],inner[index+1][j+1],rho,sigma) do f,fr,fs,r,s
                ForwardDiff.Dual{Tag}(f,ntuple(k -> fr*ForwardDiff.partials(r,k) +
                                                  fs*ForwardDiff.partials(s,k),Val(N)))
            end
        end
    end
    return fields,zk
end

xc_partials(xc,rho,sigma,orders) = xc_backend(xc,rho,sigma,orders)

"""
    evaluate_xc(xc, rho; sigma=nothing, derivatives=0:1)

Evaluate the semilocal energy and requested partial derivatives of
`f = rho * zk` at scalar inputs or equally shaped arrays. Density is total
electron number per bohr³, and sigma is the squared density gradient per
bohr⁸. Equivalent Unitful inputs are accepted. GGA requires sigma.
Output fields use Libxc names and the shape of rho. LDA sigma derivatives
are zero. `energy_density` and all derivative fields support ForwardDiff.
`zk` (energy per electron) is always primal. Explicit derivative order plus
dual nesting depth must be at most three. Libxc evaluates in FP64 for
every input type.
"""
function evaluate_xc(xc::XCFunctional,rho::AbstractArray; sigma=nothing,derivatives=0:1)
    requested = derivatives isa Number ? (derivatives,) : derivatives
    applicable(iterate,requested) && !isempty(requested) &&
        all(d -> d isa Integer && 0 <= d <= 3,requested) ||
        throw(ArgumentError("XC derivative orders must be integers between 0 and 3"))
    orders = sort!(unique!(Int[d for d in requested]))
    isnothing(sigma) && xc.gradient && throw(ArgumentError("GGA requires sigma"))
    isnothing(sigma) || (sigma isa AbstractArray && size(rho) == size(sigma)) ||
        throw(DimensionMismatch("rho and sigma must have the same shape"))
    r = vec(collect(xc_atomic.(rho,u"bohr^-3")))
    s = isnothing(sigma) ? zero(r) : vec(collect(xc_atomic.(sigma,u"bohr^-8")))
    T = float(promote_type(eltype(r),eltype(s)))
    isconcretetype(T) && T <: Real || throw(ArgumentError("XC needs concrete real input types"))
    maximum(orders)+xc_depth(T) <= 3 ||
        throw(ArgumentError("XC derivative budget exceeded: requested order $(maximum(orders)) plus $(xc_depth(T)) ForwardDiff layers exceeds three"))
    all(x -> isfinite(xc_primal(x)) && xc_primal(x) >= 0,r) &&
    all(x -> isfinite(xc_primal(x)) && xc_primal(x) >= 0,s) ||
        throw(DomainError(:density,"rho and sigma must be finite and nonnegative"))
    fields,zk = xc_partials(xc,convert(Vector{T},r),convert(Vector{T},s),orders)
    shape(x) = reshape(x,size(rho))
    result = (; (name => shape(value) for d in orders
                 for (name,value) in zip(XC_FIELDS[d+1],fields[d+1]))...)
    return isnothing(zk) ? result : (; zk=shape(zk),result...)
end

function evaluate_xc(xc::XCFunctional,rho::Number; sigma=nothing,kwargs...)
    return map(only,evaluate_xc(xc,[rho];sigma=isnothing(sigma) ? nothing : [sigma],kwargs...))
end
