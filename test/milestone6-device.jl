# Optional vendor packages are confined to tests, examples and benchmarks.
if "--amdgpu" in ARGS && "--cuda" in ARGS
    error("select exactly one GPU backend per Julia process")
elseif "--amdgpu" in ARGS
    import AMDGPU
    AMDGPU.functional() || error("AMDGPU is not functional")
    AMDGPU.allowscalar(false)
    m6_storage = AMDGPU.ROCArray
    m6_device_info = string(AMDGPU.device())
    function m6_interop(f,array)
        AMDGPU.device(array) == AMDGPU.device() || error("Libxc HIP device mismatch")
        AMDGPU.HIP.device_synchronize()
        try
            return f()
        finally
            AMDGPU.HIP.device_synchronize()
        end
    end
elseif "--cuda" in ARGS
    import CUDA
    CUDA.functional() || error("CUDA is not functional")
    CUDA.allowscalar(false)
    m6_storage = CUDA.CuArray
    m6_device_info = string(CUDA.device())
    function m6_interop(f,array)
        CUDA.device(array) == CUDA.device() || error("Libxc CUDA device mismatch")
        CUDA.context(array) == CUDA.context() || error("Libxc CUDA context mismatch")
        CUDA.device_synchronize()
        try
            return f()
        finally
            CUDA.device_synchronize()
        end
    end
else
    m6_storage = Array
    m6_device_info = Sys.CPU_NAME
end

function m6_functionals(id,storage=m6_storage)
    device_path = get(ENV,"HKQM_LIBXC_DEVICE","")
    host_path = get(ENV,"HKQM_LIBXC_HOST","")
    host_library = isempty(host_path) ? nothing : LibxcLibrary(host_path)
    cpu = XCFunctional(id;library=host_library)
    if storage === Array
        return cpu,cpu
    elseif "--staged-xc" in ARGS
        return cpu,XCFunctional(id;library=host_library,mode=:staged)
    else
        isempty(device_path) && error("set HKQM_LIBXC_DEVICE for native XC, or select --staged-xc")
        isempty(host_path) && error("set HKQM_LIBXC_HOST to the matching CPU Libxc build")
        lib = LibxcLibrary(device_path;prototype=storage(Float64[0]),interop=m6_interop)
        gpu = XCFunctional(id;library=lib,mode=:native)
        xc_metadata(cpu).library_version == xc_metadata(gpu).library_version ||
            error("native XC comparison needs matching CPU and device library versions")
        return cpu,gpu
    end
end
