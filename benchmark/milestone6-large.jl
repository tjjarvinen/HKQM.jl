# Included by milestone6.jl when HKQM_M6_LINEAR_SIZE selects a large grid.
function run_large_case(n)
    n >= 16 && n % 8 == 0 ||
        throw(ArgumentError("HKQM_M6_LINEAR_SIZE must be a multiple of eight, at least 16"))
    ne = n ÷ 8
    edges = range(ftype(-4),ftype(4);length=ne+1) .* u"bohr"
    # Adjacent Lobatto elements share one node. Reduce the last element by
    # one node so the benchmark has exactly n points per Cartesian axis.
    elements = [ElementGridLobatto(ftype,edges[i],edges[i+1],i == ne ? 8 : 9)
                for i in 1:ne]
    axis = ElementGridVectorLobatto(elements...)
    rule = AuxiliaryGrid(ftype,(0,.5,2,8,32),(8,8,8,8))
    println("Constructing host factors for ",n,"³")
    flush(stdout)
    seconds = @elapsed host = ElementGridArray(axis,axis,axis;tgrid=rule,mass_matrix=metric)
    @assert size(host) == (n,n,n)
    push!(rows,Dict("operation"=>"grid_setup","shape"=>collect(size(host)),
        "element_nodes"=>length.(elements),"cpu_construction_seconds"=>seconds,
        "box_bohr"=>[-4,4],"auxiliary_bounds_inverse_bohr"=>collect(rule.bounds),
        "auxiliary_counts"=>collect(rule.counts)))
    source = H.sample_grid(r -> ftype(exp(-sum(abs2,r)/4)),host)
    metadata = Dict{String,Any}("backend"=>"CPU")
    cpu = large_operations(host,source,metadata)
    save_results()
    if m6_storage !== Array
        GC.gc()
        seconds = @elapsed begin
            device = ElementGridArray(host;array_type=m6_storage)
            H.synchronize(H.get_backend(device.weights))
        end
        push!(rows,Dict("operation"=>"device_upload","shape"=>collect(size(device)),
                        "seconds_including_first_device_compilation"=>seconds))
        device_metadata = Dict{String,Any}("backend"=>m6_device_info)
        gpu = large_operations(device,m6_storage(source),device_metadata)
        for key in keys(cpu)
            reference,actual = cpu[key],gpu[key]
            error_norm = norm(actual-reference)
            relative_error = error_norm / max(norm(reference),eps(ftype))
            push!(rows,Dict("operation"=>"cpu_gpu_agreement","quantity"=>string(key),
                            "shape"=>collect(size(host)),"relative_error"=>relative_error))
            relative_error <= (ftype === Float32 ? 3f-4 : 1e-10) ||
                error("CPU/GPU disagreement in $key: $relative_error")
        end
        if "--amdgpu" in ARGS && isdefined(AMDGPU,:used_memory)
            pool = AMDGPU.Mem.pool_create(AMDGPU.device())
            push!(rows,Dict("operation"=>"hip_pool_checkpoint","shape"=>collect(size(device)),
                "used_bytes"=>AMDGPU.used_memory(),"reserved_bytes"=>AMDGPU.cached_memory(),
                "used_high_bytes_since_process_start"=>AMDGPU.HIP.attribute(
                    UInt64,pool,AMDGPU.HIP.hipMemPoolAttrUsedMemHigh),
                "reserved_high_bytes_since_process_start"=>AMDGPU.HIP.attribute(
                    UInt64,pool,AMDGPU.HIP.hipMemPoolAttrReservedMemHigh)))
        end
    end
end

function large_operations(grid,source,metadata)
    println("Measuring ",size(grid)," on ",metadata["backend"])
    flush(stdout)
    operations = large_green(grid,source,metadata)
    save_results()
    GC.gc()
    # The sampled lumped callable requires one full field on the device.
    workspace_bytes = max(16*1024^2,length(source)*sizeof(eltype(source)))
    V = LocalPotential((x,y,z)->ftype(-6exp(-(.25x*x+.7y*y+.9z*z)));
                       max_workspace_bytes=workspace_bytes)
    metadata = merge(metadata,Dict("local_potential_workspace_budget_bytes"=>workspace_bytes))
    state = normalize(QuantumState(grid,source))
    potential = LocalPotentialWorkspace(V,grid,source)
    load = similar(source)
    row,_ = measure(()->apply_potential!(load,V,grid,source,potential),"local_potential",grid,metadata)
    println("  ",row["operation"]," median ",row["median_seconds"]," s")
    flush(stdout)
    if "--large-electronic" in ARGS
        operations = merge(operations,large_electronic(grid,state,V,metadata))
    end
    return operations
end

function large_green(grid,source,metadata)
    workspace = GreenWorkspace(grid,source)
    load = similar(source)
    result = Dict{Symbol,Any}()
    for (name,apply) in ((:poisson,()->apply_poisson!(load,source,grid;workspace)),
                         (:helmholtz,()->apply_helmholtz!(load,source,grid,ftype(.4);workspace)))
        row,_ = measure(apply,string(name,"_raw_reused"),grid,metadata)
        row["owned_workspace_bytes"] = sum(a -> length(a)*sizeof(eltype(a)),workspace.scratch)
        # Compare the complete fields across CPU and GPU after timing.
        result[name] = Array(load)
        println("  ",row["operation"]," median ",row["median_seconds"]," s")
        flush(stdout)
    end
    scratch = workspace.scratch
    if length(scratch) == 4
        matrices = H.axis_matrices(grid.Ttensor,1)
        packed_details = merge(metadata,Dict("y_layout"=>"packed",
            "owned_workspace_bytes"=>sum(a -> length(a)*sizeof(eltype(a)),scratch)))
        measure("separable_transform",grid,packed_details) do
            H.contract_add!(load,source,matrices,scratch,true,false)
        end
        reference = Array(load)
        direct = scratch[1:2]
        direct_details = merge(metadata,Dict("y_layout"=>"direct",
            "owned_workspace_bytes"=>sum(a -> length(a)*sizeof(eltype(a)),direct)))
        measure("separable_transform",grid,direct_details) do
            H.contract_add!(load,source,matrices,direct,true,false)
        end
        isapprox(Array(load),reference;rtol=ftype === Float32 ? 3f-5 : 1e-10) ||
            error("packed and direct y contractions differ")
    end
    row,_ = measure(()->derivative_y(grid,source),"derivative_y",grid,metadata)
    println("  ",row["operation"]," median ",row["median_seconds"]," s")
    flush(stdout)
    return (; result...)
end

function large_electronic(grid,state,V,metadata)
    model = HamiltonOperator(V)
    sd = SlaterDeterminant(state)
    row,hf = measure(()->hf_energy_components(model,sd),"fixed_hf",grid,metadata;samples=1)
    row["energy_hartree"] = ustrip(u"hartree",hf.total)
    save_results()
    println("  ",row["operation"]," median ",row["median_seconds"]," s")
    flush(stdout)
    cpu_xc,selected_xc = m6_functionals(:pbe0,H.on_cpu(grid.weights) ? Array : m6_storage)
    batch = setting("HKQM_M6_LARGE_XC_BATCH",128)
    xc_meta = merge(metadata,Dict("xc_batch_size"=>batch,
        "xc_mode"=>string(xc_metadata(selected_xc).mode),
        "libxc_version"=>string(xc_metadata(selected_xc).library_version)))
    try
        row,energy = measure(()->xc_energy(selected_xc,sd;batch_size=batch),"pbe0_xc_energy",
                             grid,xc_meta;samples=1)
        row["energy_hartree"] = ustrip(u"hartree",energy)
        save_results()
        println("  ",row["operation"]," median ",row["median_seconds"]," s")
        flush(stdout)
        options = (;maxiter=1,verbosity=0,shift=-2,damping=.7)
        sweep_energies = Dict{Symbol,Float64}()
        for (name,solve,details) in (
                ("rhf_one_sweep",()->rhf(model,sd;options...),metadata),
                ("pbe0_one_sweep",()->dft(model,sd;functional=selected_xc,xc_batch_size=batch,options...),xc_meta))
            row,scf = measure(solve,name,grid,details;samples=1)
            row["iterations"] = scf.iterations
            row["status"] = string(scf.status)
            row["energy_hartree"] = ustrip(u"hartree",scf.energy.total)
            sweep_energies[Symbol(name)] = row["energy_hartree"]
            save_results()
            println("  ",name," median ",row["median_seconds"]," s")
            flush(stdout)
        end
        return (; hf_energy=ustrip(u"hartree",hf.total),xc_energy=ustrip(u"hartree",energy),
                sweep_energies...)
    finally
        close(cpu_xc)
        selected_xc === cpu_xc || close(selected_xc)
    end
end
