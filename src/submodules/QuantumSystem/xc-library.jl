const XC_ON_DEVICE = Cint(1 << 18)
const XC_ON_HOST = Cint(1 << 19)

"""
    LibxcLibrary(path; prototype=nothing, interop=nothing)

Select a Libxc 7.2.2 shared library. For a device build, pass a resident
array as `prototype` and an `interop(f, array)` callback. The callback
must check that the runtime, device and context match the selected binary
and array, order outstanding writes before calling `f()`, and wait for
Libxc device work before returning. It must leave the context valid for
functional initialization, evaluation and destruction. The prototype
specifies the array backend and is retained for handle lifetime management.
"""
mutable struct LibxcLibrary{A,F}
    handle::Ptr{Cvoid}
    version::VersionNumber
    prototype::A
    interop::F
end

xc_symbol(lib, name) = Libdl.dlsym(lib.handle,name)

function LibxcLibrary(path::AbstractString;prototype=nothing,interop=nothing)
    isfile(path) || throw(ArgumentError("Libxc library does not exist: $path"))
    native = !isnothing(prototype)
    if native
        !on_cpu(prototype) && !isnothing(interop) ||
            throw(ArgumentError("native Libxc needs a device prototype and runtime interoperability callback"))
    elseif !isnothing(interop)
        throw(ArgumentError("Libxc interoperability callback requires a device prototype"))
    end
    # Keep internal calls in this build bound to its own definitions, even
    # when Libxc.jl has already loaded a different SONAME-compatible build.
    handle = Libdl.dlopen(realpath(path),Libdl.RTLD_LOCAL | Libdl.RTLD_NOW | Libdl.RTLD_DEEPBIND)
    try
        version = VersionNumber(unsafe_string(ccall(Libdl.dlsym(handle,:xc_version_string),Cstring,())))
        version == v"7.2.2" || throw(ArgumentError("external Libxc adapter expects version 7.2.2, got $version"))
        flags = ccall(Libdl.dlsym(handle,:xc_func_info_get_default_flags),Cint,())
        expected = native ? XC_ON_DEVICE : XC_ON_HOST
        flags & (XC_ON_HOST | XC_ON_DEVICE) == expected ||
            throw(ArgumentError("selected Libxc library was not configured for the requested host/device mode"))
        return finalizer(lib -> Libdl.dlclose(lib.handle),LibxcLibrary(handle,version,prototype,interop))
    catch
        Libdl.dlclose(handle)
        rethrow()
    end
end

function xc_context(f, lib::LibxcLibrary, array=lib.prototype)
    isnothing(lib.prototype) && return f()
    check_backend(lib.prototype,array)
    return lib.interop(f,array)
end

mutable struct ExternalXCComponent{L,M}
    library::L
    pointer::Ptr{Cvoid}
    metadata::M
end

function Base.close(f::ExternalXCComponent)
    p = f.pointer
    p == C_NULL && return nothing
    xc_context(f.library) do
        ccall(xc_symbol(f.library,:xc_func_end),Cvoid,(Ptr{Cvoid},),p)
        ccall(xc_symbol(f.library,:xc_func_free),Cvoid,(Ptr{Cvoid},),p)
        f.pointer = C_NULL
    end
    return nothing
end

function external_component(lib,id)
    return xc_context(lib) do
        number = ccall(xc_symbol(lib,:xc_functional_get_number),Cint,(Cstring,),string(id))
        number > 0 || throw(ArgumentError("unknown or unsupported Libxc functional $id"))
        p = ccall(xc_symbol(lib,:xc_func_alloc),Ptr{Cvoid},())
        p == C_NULL && throw(OutOfMemoryError())
        location = isnothing(lib.prototype) ? XC_ON_HOST : XC_ON_DEVICE
        status = ccall(xc_symbol(lib,:xc_func_init_flags),Cint,
                       (Ptr{Cvoid},Cint,Cint,Cint),p,number,1,location)
        if status != 0
            ccall(xc_symbol(lib,:xc_func_free),Cvoid,(Ptr{Cvoid},),p)
            throw(ArgumentError("Libxc could not initialize $id (status $status)"))
        end
        try
            info = ccall(xc_symbol(lib,:xc_func_get_info),Ptr{Cvoid},(Ptr{Cvoid},),p)
            kind_num = ccall(xc_symbol(lib,:xc_func_info_get_kind),Cint,(Ptr{Cvoid},),info)
            family_num = ccall(xc_symbol(lib,:xc_func_info_get_family),Cint,(Ptr{Cvoid},),info)
            mask = ccall(xc_symbol(lib,:xc_func_info_get_flags),Cint,(Ptr{Cvoid},),info)
            name = unsafe_string(ccall(xc_symbol(lib,:xc_func_info_get_name),Cstring,(Ptr{Cvoid},),info))
            family = get(Libxc.FAMILIYMAP,family_num,:unsupported)
            kind = get(Libxc.KINDMAP,kind_num,:unsupported)
            flags = Libxc.extract_flags(mask)
            derivatives = Tuple(d for d in 0:3 if isodd(mask >> d))
            mask & location != 0 || throw(ArgumentError("Libxc $id did not initialize in the requested location"))
            # The xc_func_type layout in the 7.2.2 headers has the same
            # dimensions and threshold fields as the generated 7.0 bindings.
            data = unsafe_load(Ptr{Libxc.xc_func_type}(p))
            data.nspin == 1 && data.dim.rho == 1 ||
                throw(ArgumentError("unexpected Libxc layout for $id"))
            fraction = family === :hyb_gga ?
                ccall(xc_symbol(lib,:xc_hyb_exx_coef),Cdouble,(Ptr{Cvoid},),p) : 0.0
            metadata = (; identifier=id,name,kind,family,flags,derivatives,
                        density_threshold=data.dens_threshold,sigma_threshold=data.sigma_threshold,
                        exx_coefficient=fraction,mask)
            component = ExternalXCComponent(lib,p,metadata)
            if isnothing(lib.prototype)
                return finalizer(close,component)
            end
            return finalizer(component) do f
                # Runtime synchronization may yield, so use a separate task
                # for nondeterministic cleanup. close(xc) is deterministic.
                f.pointer == C_NULL || (@async close(f))
            end
        catch
            ccall(xc_symbol(lib,:xc_func_end),Cvoid,(Ptr{Cvoid},),p)
            ccall(xc_symbol(lib,:xc_func_free),Cvoid,(Ptr{Cvoid},),p)
            rethrow()
        end
    end
end

# The flat 7.2 API uses raw addresses, including for device memory. Array
# ownership is held on the Julia side until the interop callback completes.
xc_address(array) = Ptr{Cdouble}(UInt(pointer(array)))
xc_address(::Nothing) = Ptr{Cdouble}(C_NULL)

function external_evaluate(f,r,s,orders)
    lib = f.library
    lda = f.metadata.family === :lda
    names = lda ? (:zk,:vrho,:v2rho2,:v3rho3) :
        (:zk,:vrho,:vsigma,:v2rho2,:v2rhosigma,:v2sigma2,:v3rho3,:v3rho2sigma,:v3rhosigma2,:v3sigma3)
    degrees = lda ? (0,1,2,3) : (0,1,1,2,2,2,3,3,3,3)
    arrays = map(d -> d in orders ? similar(r) : nothing,degrees)
    GC.@preserve f r s arrays begin
        xc_context(lib,r) do
            p = f.pointer
            p == C_NULL && throw(ArgumentError("Libxc functional is closed"))
            rho = xc_address(r)
            n = length(r)
            out = map(xc_address,arrays)
            null = xc_address(nothing)
            if lda
                ccall(xc_symbol(lib,:xc_lda),Cvoid,
                      (Ptr{Cvoid},Csize_t,Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble}),
                      p,n,rho,out[1],out[2],out[3],out[4],null)
            else
                ccall(xc_symbol(lib,:xc_gga),Cvoid,
                      (Ptr{Cvoid},Csize_t,Ptr{Cdouble},Ptr{Cdouble},
                       Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},
                       Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},
                       Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble},Ptr{Cdouble}),
                      p,n,rho,xc_address(s),out[1],out[2],out[3],out[4],out[5],out[6],
                      out[7],out[8],out[9],out[10],null,null,null,null,null)
            end
        end
    end
    return (; (name => a for (name,a) in zip(names,arrays) if !isnothing(a))...)
end
