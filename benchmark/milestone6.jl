import HKQM
using HKQM: UnitfulAtomic, @u_str, ustrip
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using LinearAlgebra, Statistics, TOML

const H = HKQM.HelmholtzKernel
const Q = HKQM.QuantumSystem
include(joinpath(@__DIR__,"..","test","milestone6-device.jl"))

setting(name,default) = parse(Int,get(ENV,name,string(default)))
const repetitions = setting("HKQM_M6_REPETITIONS",5)
const output = get(ENV,"HKQM_M6_OUTPUT",joinpath(@__DIR__,"milestone6-results","local.toml"))
const rows = Dict{String,Any}[]
const ftype = "--fp32" in ARGS ? Float32 : Float64
const metric = "--lumped" in ARGS ? :lumped : :exact

function measure(f, name, grid, metadata=Dict{String,Any}(); samples=repetitions)
    backend = H.get_backend(grid.weights)
    run() = begin
        result = f()
        H.synchronize(backend)
        return result
    end
    cold_seconds = @elapsed run()
    times = Float64[]
    host_bytes = Int[]
    result = nothing
    for _ in 1:samples
        sample = @timed run()
        push!(times,sample.time)
        push!(host_bytes,sample.bytes)
        result = sample.value
    end
    row = merge(Dict{String,Any}(
        "operation"=>name, "shape"=>collect(size(grid)),
        "precision"=>string(ftype), "metric"=>string(grid.mass_matrix),
        "auxiliary_points"=>length(first(grid.Ttensor).nodes),
        "cold_seconds"=>cold_seconds, "samples_seconds"=>times,
        "median_seconds"=>median(times),"samples_host_allocated_bytes"=>host_bytes),metadata)
    push!(rows,row)
    return row,result
end

function run_case(order, elements)
    bounds = range(ftype(-4),ftype(4);length=elements+1) .* u"bohr"
    axis = ElementGridVectorLobatto(ftype,ElementVector(bounds...),order)
    rule = AuxiliaryGrid(ftype,(0,.5,2,8,32),(8,8,8,8))
    # Time BigFloat construction and allocation/transfer separately.
    cold_cpu = @elapsed ElementGridArray(axis,axis,axis;tgrid=rule,mass_matrix=metric)
    cpu = @elapsed host = ElementGridArray(axis,axis,axis;tgrid=rule,mass_matrix=metric)
    setup = @elapsed begin
        grid = m6_storage === Array ? host : ElementGridArray(host;array_type=m6_storage)
        H.synchronize(H.get_backend(grid.weights))
    end
    push!(rows,Dict("operation"=>"grid_setup","shape"=>collect(size(grid)),
                    "order"=>order,"elements_per_axis"=>elements,
                    "cpu_cold_seconds"=>cold_cpu,"cpu_warmed_seconds"=>cpu,
                    "selected_backend_upload_seconds"=>setup))
    source = H.sample_grid(r -> ftype(exp(-sum(abs2,r)/4)),grid)
    green = GreenWorkspace(grid,source)
    load = similar(source)
    measure("poisson_raw_reused",grid) do
        apply_poisson!(load,source,grid;workspace=green)
    end
    for S in (ftype,Complex{ftype})
        x = S.(source)
        workspace = GreenWorkspace(grid,x)
        dest = similar(x)
        row,_ = measure("helmholtz_raw_reused",grid,Dict("coefficient_type"=>string(S))) do
            apply_helmholtz!(dest,x,grid,ftype(.4);workspace)
        end
        row["owned_workspace_bytes"] = sum(a -> length(a)*sizeof(eltype(a)),workspace.scratch)
        if m6_storage !== Array && S <: Complex
            cached = GreenWorkspace(grid,x;cache_factors=true)
            reference = Array(dest)
            row,_ = measure("helmholtz_raw_cached_complex",grid) do
                apply_helmholtz!(dest,x,grid,ftype(.4);workspace=cached)
            end
            isapprox(Array(dest),reference;rtol=ftype === Float32 ? 3f-5 : 2e-12) ||
                error("cached and mixed-complex contractions differ")
            row["owned_workspace_bytes"] = sum(a -> length(a)*sizeof(eltype(a)),cached.scratch)
            row["cached_factor_bytes_upper_bound"] = sum(k -> length(k.Tmat)*sizeof(S),cached.kernels)
        end
    end
    if m6_storage !== Array
        scratch = green.scratch
        matrices = H.axis_matrices(grid.Ttensor,1)
        packed = similar(source)
        H.contract_add!(packed,source,matrices,scratch,true,false)
        H.contract_add!(load,source,matrices,scratch[1:2],true,false)
        isapprox(Array(packed),Array(load);rtol=ftype === Float32 ? 3f-5 : 2e-12) ||
            error("packed and direct y contractions differ")
        for (layout,buffers) in (("packed",scratch),("direct",scratch[1:2]))
            measure("separable_transform",grid,Dict("y_layout"=>layout,
                "owned_workspace_bytes"=>sum(a -> length(a)*sizeof(eltype(a)),buffers))) do
                H.contract_add!(load,source,matrices,buffers,true,false)
            end
        end
        second = GreenWorkspace(grid,source)
        second_load = similar(source)
        first_run() = apply_helmholtz!(load,source,grid,ftype(.4);workspace=green)
        second_run() = apply_helmholtz!(second_load,source,grid,ftype(.6);workspace=second)
        measure("two_helmholtz_sequential",grid) do
            first_run()
            second_run()
        end
        reference = (Array(load),Array(second_load))
        measure("two_helmholtz_task_concurrent",grid) do
            @sync begin
                Threads.@spawn begin
                    first_run()
                    H.synchronize(H.get_backend(load))
                end
                Threads.@spawn begin
                    second_run()
                    H.synchronize(H.get_backend(second_load))
                end
            end
        end
        isapprox(Array(load),reference[1]) && isapprox(Array(second_load),reference[2]) ||
            error("sequential and concurrent Helmholtz images differ")
    end
    errors = poisson_accuracy(grid)
    push!(rows,Dict("operation"=>"poisson_accuracy","shape"=>collect(size(grid)),
                    "relative_l2_error"=>errors.metrics.relative_l2_error,
                    "max_absolute_error"=>errors.metrics.max_absolute_error))
    measure(() -> derivative_y(grid,source),"derivative_y",grid)
    ψ = normalize(QuantumState(grid,source))
    V = LocalPotential((x,y,z)->ftype(-6exp(-(.25x*x+.7y*y+.9z*z)));
                       quadrature=order+2)
    model = HamiltonOperator(V)
    sd = SlaterDeterminant(ψ)
    potential_workspace = LocalPotentialWorkspace(V,grid,source)
    measure(() -> apply_potential!(load,V,grid,source,potential_workspace),"local_potential",grid)
    measure(() -> hf_energy_components(model,sd),"fixed_hf",grid)
    one_sweep = (;maxiter=1,verbosity=0,shift=-2,damping=.7)
    measure(() -> rhf(model,sd;one_sweep...),"rhf_one_sweep",grid)
    host_xc,xc = m6_functionals(:pbe0)
    for batch in (1,4,16)
        details = Dict{String,Any}("xc_batch_size"=>batch,"xc_mode"=>string(xc_metadata(xc).mode),
                       "libxc_version"=>string(xc_metadata(xc).library_version))
        estimate = Q.estimate_execution_bytes(grid;xc=true,xc_batch_size=batch)
        details["estimated_logical_bytes"] = Dict(string(k)=>v for (k,v) in pairs(estimate))
        row,energy = measure(() -> xc_energy(xc,sd;batch_size=batch),"pbe0_xc_energy",grid,details)
        row["energy_hartree"] = ustrip(u"hartree",energy)
        measure(() -> dft(model,sd;functional=xc,xc_batch_size=batch,one_sweep...),
                "pbe0_one_sweep",grid,details)
    end
    if "--converge" in ARGS
        options = (;verbosity=0,shift=-2,damping=.7,maxiter=750,energy_tol=nothing,
                   overlap_tol=nothing,residual_tol=ftype === Float32 ? 1f-4 : 5e-6)
        for (name,solve) in (("eigensolve",()->eigensolve(model,(ψ,);options...)),
                              ("rhf",()->rhf(model,sd;options...)),
                              ("pbe0",()->dft(model,sd;functional=xc,xc_batch_size=4,options...)))
            row,result = measure(solve,name,grid)
            row["converged"] = result.converged
            row["iterations"] = result.iterations
            row["ritz_energies_hartree"] = ustrip.(u"hartree",result.energies)
        end
    end
    close(host_xc)
    close(xc)
end

function save_results()
    mkpath(dirname(output))
    records = Dict{String,Any}("julia"=>string(VERSION),"julia_threads"=>Threads.nthreads(),
        "blas_threads"=>BLAS.get_num_threads(),"cpu"=>Sys.CPU_NAME,"ram_bytes"=>Sys.total_memory(),
        "device"=>m6_device_info,"os"=>string(Sys.KERNEL),
        "kernelabstractions"=>string(pkgversion(H.KernelAbstractions)),
        "libxc_wrapper"=>string(pkgversion(Q.Libxc)),
        "driver_peak_memory"=>"unavailable","rows"=>rows)
    if "--amdgpu" in ARGS
        records["amdgpu_version"] = string(pkgversion(AMDGPU))
        records["rocm_hip_version"] = string(AMDGPU.HIP.runtime_version())
        if isdefined(AMDGPU,:used_memory)
            records["hip_pool_used_final_bytes"] = AMDGPU.used_memory()
            records["hip_pool_reserved_final_bytes"] = AMDGPU.cached_memory()
            pool = AMDGPU.Mem.pool_create(AMDGPU.device())
            for (label,attribute) in (("hip_pool_used_high_bytes",:hipMemPoolAttrUsedMemHigh),
                                      ("hip_pool_reserved_high_bytes",:hipMemPoolAttrReservedMemHigh))
                if isdefined(AMDGPU.HIP,attribute)
                    records[label] = AMDGPU.HIP.attribute(UInt64,pool,getfield(AMDGPU.HIP,attribute))
                end
            end
        end
    elseif "--cuda" in ARGS
        records["cuda_wrapper_version"] = string(pkgversion(CUDA))
        records["cuda_runtime_version"] = string(CUDA.runtime_version())
    end
    open(output,"w") do io
        TOML.print(io,records)
    end
    println(output)
end

repetitions > 0 || error("HKQM_M6_REPETITIONS must be positive")
linear_sizes = parse.(Int,split(get(ENV,"HKQM_M6_LINEAR_SIZE","0"),','))
if linear_sizes == [0]
    run_case(setting("HKQM_M6_ORDER",4),setting("HKQM_M6_ELEMENTS",2))
    save_results()
else
    include("milestone6-large.jl")
    for n in linear_sizes
        run_large_case(n)
        save_results()
        GC.gc()
    end
end
