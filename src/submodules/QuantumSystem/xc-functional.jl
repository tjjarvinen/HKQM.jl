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
    XCFunctional(identifier; mode=:auto, library=nothing)
    XCFunctional(exchange, correlation; mode=:auto, library=nothing)

Resolve an unpolarized Libxc functional or a semilocal exchange/correlation
pair. Named recipes include `:lda` (Slater + VWN5), `:pbe`, `:blyp`,
`:bp86`, `:kt2`, `:pbe0` and `:b3lyp` (Libxc's VWN-RPA variant).
Standard Libxc identifiers also work. With device arrays, `mode=:staged`
runs XC batches on CPU Libxc and transfers the results back to the device.
`mode=:native` uses a configured device `LibxcLibrary`. CPU arrays use
CPU Libxc. Use `close(functional)` to release library resources and
[`xc_metadata`](@ref) to inspect derivative support.
"""
struct XCFunctional{F,L}
    _components::F
    _lock::ReentrantLock
    gradient::Bool
    exact_exchange::Float64
    library::L
    mode::Symbol

    function XCFunctional(identifier::Union{Symbol,AbstractString},
                          correlation::Union{Symbol,AbstractString,Nothing}=nothing;
                          library=nothing, mode::Symbol=:auto)
        library isa Union{Nothing,LibxcLibrary} || throw(ArgumentError("invalid Libxc library"))
        mode in (:auto,:cpu,:staged,:native) || throw(ArgumentError("unknown XC mode $mode"))
        native_library = !isnothing(library) && !isnothing(library.prototype)
        native_library && mode === :auto && (mode = :native)
        native_library == (mode === :native) ||
            throw(ArgumentError("native XC requires an explicitly selected device Libxc library and mode=:native"))
        id = Symbol(lowercase(string(identifier)))
        ids = isnothing(correlation) ? get(XC_STANDARD,id,(id,)) :
              (id,Symbol(lowercase(string(correlation))))
        components = map(id -> checked_libxc(id,library),ids)
        info = map(component_metadata,components)
        if length(info) == 2
            x,c = info
            x.kind === :exchange && c.kind === :correlation &&
                all(f -> f.family in (:lda,:gga),info) ||
                throw(ArgumentError("provide a semilocal exchange identifier followed by a semilocal correlation identifier"))
        end
        fraction = sum(f -> f.exx_coefficient,info)
        isfinite(fraction) && 0 <= fraction <= 1 ||
            throw(ArgumentError("unsupported exact-exchange fraction for $ids"))
        new{typeof(components),typeof(library)}(components,ReentrantLock(),
            any(xc_is_gga,info),fraction,library,mode)
    end
end

xc_is_gga(f) = f.family in (:gga,:hyb_gga)

function component_metadata(f::Libxc.Functional)
    return (; identifier=f.identifier,name=f.name,family=f.family,kind=f.kind,
            derivatives=Tuple(Libxc.supported_derivatives(f)),flags=Tuple(f.flags),
            density_threshold=f.density_threshold,sigma_threshold=f.sigma_threshold,
            exx_coefficient=something(f.exx_coefficient,0.0))
end
component_metadata(f::ExternalXCComponent) = f.metadata

function checked_libxc(id,library)
    id in (:gga_xc_b97_d,:gga_xc_b97_3c) &&
        throw(ArgumentError("$id requires dispersion or other corrections outside Libxc"))
    if isnothing(library)
        id in Libxc.available_functionals() ||
            throw(ArgumentError("unknown or unsupported Libxc functional $id; use its canonical identifier"))
    end
    component = isnothing(library) ? Libxc.Functional(id;n_spin=1) : external_component(library,id)
    f = component_metadata(component)
    :dim3 in f.flags && f.kind in (:exchange,:correlation,:exchange_correlation) ||
        throw(ArgumentError("$id must be a three-dimensional exchange/correlation functional"))
    :vv10 in f.flags && throw(ArgumentError("$id requires nonlocal correlation"))
    f.family in (:lda,:gga,:hyb_gga) ||
        throw(ArgumentError("$id has unsupported family $(f.family); use LDA, GGA or global hybrid GGA"))
    any(flag -> flag in f.flags,(:hyb_cam,:hyb_camy,:hym_camy,:hyb_lc,:hyb_lcy)) &&
        throw(ArgumentError("$id requires range-separated exchange"))
    check_xc_orders(f,0:1)
    return component
end

function check_xc_orders(f,orders)
    supported = f.derivatives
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
    components = map(xc._components) do component
        f = component_metadata(component)
        (; f.identifier,f.name,f.family,f.kind,f.derivatives,f.density_threshold,
           f.sigma_threshold,flags=Tuple(f.flags))
    end
    version = isnothing(xc.library) ? VersionNumber(unsafe_string(Libxc.xc_version_string())) : xc.library.version
    return (; components,exact_exchange=xc.exact_exchange,wrapper_version=pkgversion(Libxc),
            library_version=version,backend_type=Float64,mode=xc.mode)
end

function Base.close(xc::XCFunctional)
    lock(xc._lock) do
        foreach(f -> f isa ExternalXCComponent && close(f),xc._components)
    end
    return nothing
end

const XC_FIELDS = ((:energy_density,),(:vrho,:vsigma),
    (:v2rho2,:v2rhosigma,:v2sigma2),(:v3rho3,:v3rho2sigma,:v3rhosigma2,:v3sigma3))

xc_depth(::Type) = 0
xc_depth(::Type{ForwardDiff.Dual{Tag,T,N}}) where {Tag,T,N} = 1+xc_depth(T)
xc_primal(x) = x
xc_primal(x::ForwardDiff.Dual) = xc_primal(ForwardDiff.value(x))
xc_atomic(x,units) = x
xc_atomic(x::Unitful.AbstractQuantity,units) = ustrip(units,x)

function component_evaluate(f::Libxc.Functional,r,s,orders)
    args = Libxc.is_gga(f) ? (; sigma=s) : (;)
    return Libxc.evaluate(f;rho=r,derivatives=orders,args...)
end
component_evaluate(f::ExternalXCComponent,r,s,orders) = external_evaluate(f,r,s,orders)

function xc_backend(xc,rho::AbstractVector{R},sigma::AbstractVector{R},orders) where {R<:Real}
    mode = xc_execution_mode(xc,rho)
    info = map(component_metadata,xc._components)
    foreach(f -> check_xc_orders(f,orders),info)
    r = R === Float64 && rho isa DenseArray ? rho : Float64.(rho)
    s = R === Float64 && sigma isa DenseArray ? sigma : Float64.(sigma)
    for (name,values) in ((:rho,r),(:sigma,s))
        all(x -> isfinite(x) && x >= 0,values) ||
            throw(DomainError(name,"XC inputs must be finite and nonnegative at the FP64 boundary"))
    end
    staged = mode === :staged
    inputs = staged ? (Array(r),Array(s)) : (r,s)
    results = if isempty(r)
        nothing
    else
        lock(xc._lock) do
            map(f -> component_evaluate(f,inputs...,orders),xc._components)
        end
    end
    function combine(name,includes_sigma=false)
        field = fill!(similar(inputs[1]),0.0)
        if !isnothing(results)
            for (f,result) in zip(info,results)
                includes_sigma && !xc_is_gga(f) && continue
                haskey(result,name) ||
                    throw(ArgumentError("Libxc functional $(f.identifier) did not return $name"))
                field .+= vec(result[name])
            end
        end
        return staged ? on_storage(r,field) : field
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
function xc_partials(xc,rho::AbstractVector{ForwardDiff.Dual{Tag,R,N}},
                     sigma::AbstractVector{ForwardDiff.Dual{Tag,R,N}},orders) where {Tag,R,N}
    !on_cpu(rho) && xc_depth(R) > 0 && throw(ArgumentError("device XC supports one ForwardDiff layer"))
    needed = sort!(union(orders,orders .+ 1))
    inner,zk = xc_partials(xc,ForwardDiff.value.(rho),ForwardDiff.value.(sigma),needed)
    reconstruct(f,fr,fs,r,s) = ForwardDiff.Dual{Tag}(f,
        ntuple(k -> fr*ForwardDiff.partials(r,k) + fs*ForwardDiff.partials(s,k),Val(N)))
    fields = ntuple(4) do index
        index-1 in orders || return nothing
        ntuple(index) do j
            reconstruct.(inner[index][j],inner[index+1][j],inner[index+1][j+1],rho,sigma)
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
    r = vec(xc_atomic.(rho,u"bohr^-3"))
    s = isnothing(sigma) ? fill!(similar(r),zero(eltype(r))) : vec(xc_atomic.(sigma,u"bohr^-8"))
    check_backend(r,s)
    T = float(promote_type(eltype(r),eltype(s)))
    isconcretetype(T) && T <: Real || throw(ArgumentError("XC needs concrete real input types"))
    maximum(orders)+xc_depth(T) <= 3 ||
        throw(ArgumentError("XC derivative budget exceeded: requested order $(maximum(orders)) plus $(xc_depth(T)) ForwardDiff layers exceeds three"))
    all(x -> isfinite(xc_primal(x)) && xc_primal(x) >= 0,r) &&
    all(x -> isfinite(xc_primal(x)) && xc_primal(x) >= 0,s) ||
        throw(DomainError(:density,"rho and sigma must be finite and nonnegative"))
    fields,zk = xc_partials(xc,T.(r),T.(s),orders)
    shape(x) = reshape(x,size(rho))
    result = (; (name => shape(value) for d in orders
                 for (name,value) in zip(XC_FIELDS[d+1],fields[d+1]))...)
    return isnothing(zk) ? result : (; zk=shape(zk),result...)
end

function evaluate_xc(xc::XCFunctional,rho::Number; sigma=nothing,kwargs...)
    return map(only,evaluate_xc(xc,[rho];sigma=isnothing(sigma) ? nothing : [sigma],kwargs...))
end

required_functional(::Nothing) = throw(ArgumentError("select an XC functional explicitly, for example functional=:pbe"))
required_functional(f) = f

function xc_execution_mode(xc,prototype)
    if on_cpu(prototype)
        xc.mode === :native && throw(ArgumentError("native device Libxc requires a device density"))
        return :cpu
    end
    xc.mode === :staged && return :staged
    xc.mode === :native || throw(ArgumentError(
        "$(storage_type(prototype)) uses native device Libxc by default. Configure a compatible " *
        "LibxcLibrary with a device prototype and interop callback using xc_library, or explicitly " *
        "select XCFunctional(identifier; mode=:staged)."))
    check_backend(xc.library.prototype,prototype)
    return :native
end

function functional_config(xc)
    ids = map(f -> component_metadata(f).identifier,xc._components)
    return (; ids,library=xc.library,mode=xc.mode)
end

function resolve_xc(functional,grid;xc_library=nothing)
    required_functional(functional)
    xc = if functional isa XCFunctional
        isnothing(xc_library) || throw(ArgumentError("configure the library on the XCFunctional or use xc_library with an identifier"))
        functional
    else
        mode = isnothing(xc_library) || isnothing(xc_library.prototype) ? :auto : :native
        XCFunctional(functional;library=xc_library,mode)
    end
    xc_execution_mode(xc,grid.weights)
    return xc
end

restore_functional(config) = XCFunctional(config.ids...;config.library,config.mode)
