# Run from the repository root with julia --project -t4 benchmark/milestone1.jl [output_dir] [case ...]
import HKQM
using HKQM.HelmholtzKernel
using HKQM.QuantumSystem
using LinearAlgebra
using Unitful, UnitfulAtomic
using CSV
using Statistics: median
using InteractiveUtils: versioninfo

const APPLICATION_SAMPLES = 3
const SETUP_SAMPLES = 2
outdir = isempty(ARGS) ? mktempdir(;cleanup=false) : mkpath(first(ARGS))
BLAS.set_num_threads(1)

const BOUNDS = (0.,0.125,0.5,2.,8.,32.,128.,512.,2048.,8192.)
const COUNTS = (20,18,18,16,12,10,10,10,10)
const AXIS = (-6.,-3.,0.,3.,6.)
const THREADS = min(4,Threads.nthreads())

function run_setup(build)
    first_seconds = @elapsed build()
    times = Float64[]
    local grid
    for _ in 1:SETUP_SAMPLES
        GC.gc()
        push!(times,@elapsed grid=build())
    end
    return grid,first_seconds,median(times)
end

function study_case!(rows, label; N=16, T=Float64, kernel_type=T, bits=256, tasks=THREADS,
                     spatial_bounds=(AXIS,AXIS,AXIS), bounds=BOUNDS, counts=COUNTS,
                     basis=:lobatto, modes=(:exact,), cases=((1.,(0.,0.,0.),nothing),
                                                            (1.,(0.,0.,0.),1.)))
    length(ARGS) < 2 || label in ARGS[2:end] || return
    q = AuxiliaryGrid(T,bounds,counts)
    make_vec = basis === :lobatto ? ElementGridVectorLobatto : ElementGridVectorLegendre
    axes = Dict()
    grids = map(spatial_bounds) do b
        get!(axes,b) do
            make_vec(T,ElementVector(b...),N)
        end
    end
    grid,first_setup,setup = run_setup() do
        ElementGridArray(grids...; tgrid=q,kernel_type,precision=bits,ntasks=tasks,mass_matrix=first(modes))
    end
    kernels = unique(collect(grid.Ttensor))
    kernel_bytes = Base.summarysize(kernels)
    for mass in modes, (alpha,center,k) in cases
        p = isnothing(k) ? poisson_accuracy(grid;alpha,center,arrays=true,mass_matrix=mass) :
                           helmholtz_accuracy(grid;alpha,center,k=T(k),arrays=true,mass_matrix=mass)
        source = p.data.source
        timed_apply() = isnothing(k) ? apply_poisson(grid,source;mass_matrix=mass) :
                                      apply_helmholtz(grid,source,T(k);mass_matrix=mass)
        runs = [@timed timed_apply() for _ in 1:APPLICATION_SAMPLES]
        load = similar(source)
        if isnothing(k)
            apply_poisson!(load,source,grid.Ttensor...)
        else
            apply_helmholtz!(load,source,grid.Ttensor...,T(k))
        end
        dest = copy(load)
        project_load!(dest,grid;mass_matrix=mass)
        projections = map(1:APPLICATION_SAMPLES) do _
            copyto!(dest,load)
            @timed project_load!(dest,grid;mass_matrix=mass)
        end
        overlap = dot(vec(source),vec(load))
        row = (; label, basis, mass, N, degree=N-1,
                spatial_bounds=string(spatial_bounds), shape=string(size(grid)),
                bounds=string(bounds), counts=string(counts), auxiliary_points=length(q.nodes),
                cutoff=last(bounds), kernel_type=string(kernel_type), construction_bits=bits, tasks,
                alpha, center=string(center), equation=isnothing(k) ? "Poisson" : "Helmholtz",
                k=something(k,missing), max_absolute_error=p.metrics.max_absolute_error,
                weighted_rms_error=p.metrics.weighted_rms_error,
                relative_l2_error=p.metrics.relative_l2_error, integrated_error=p.metrics.integrated_error,
                integrated_reference=p.metrics.integrated_reference,
                galerkin_overlap=overlap, kernel_bytes,
                workspace_array_bytes=sizeof(T)*length(source)*(mass === :exact && basis === :lobatto ? 3 : 2),
                cached_allocation_bytes=median(getproperty.(runs,:bytes)),
                setup_samples=SETUP_SAMPLES, first_setup_seconds=first_setup, setup_seconds=setup,
                samples=APPLICATION_SAMPLES, first_application_seconds=p.metrics.application_seconds,
                application_seconds=median(getproperty.(runs,:time)),
                projection_seconds=median(getproperty.(projections,:time)))
        push!(rows,row)
    end
    println("Finished ",label)
    flush(stdout)
    CSV.write(joinpath(outdir,"accuracy.csv"),rows)
end

rows = NamedTuple[]
study_case!(rows,"reference"; modes=(:exact,:lumped),
    cases=((1.,(0.,0.,0.),nothing),(1.,(0.,0.,0.),0.),(1.,(0.,0.,0.),0.15),
           (1.,(0.,0.,0.),1.),(1.,(0.,0.,0.),4.),(1.4,(0.08,-0.6,0.2),nothing),
           (0.65,(0.25,-0.45,0.15),0.7)))
study_case!(rows,"legendre"; basis=:legendre)
for N in (8,12,24,32)
    study_case!(rows,"order_$N";N,modes=N in (12,24) ? (:exact,:lumped) : (:exact,))
end
for box in (3.,4.5)
    b = (-box,-box/2,0.,box/2,box)
    study_case!(rows,"box_$box"; spatial_bounds=(b,b,b))
end
study_case!(rows,"anisotropic";
    spatial_bounds=(AXIS,(-5.5,-2.8,0.2,2.4,6.1),(-6.3,-2.,0.1,2.2,6.)),
    cases=((0.8,(0.05,0.18,-0.04),nothing),(0.8,(0.05,0.18,-0.04),0.6)))
for cutoff_index in (6,7,8,9)
    study_case!(rows,"cutoff_$(BOUNDS[cutoff_index])";
                bounds=BOUNDS[1:cutoff_index],counts=COUNTS[1:cutoff_index-1])
end
study_case!(rows,"fewer_nodes"; counts=map(n -> max(3,n÷2),COUNTS))
study_case!(rows,"same_count_other_intervals";
            bounds=(0.,1.,4.,16.,64.,256.,1024.,4096.,6000.,8192.))
study_case!(rows,"default_aux";bounds=(0.,20.,100.,800.),counts=32)
study_case!(rows,"float32";T=Float32)
study_case!(rows,"float32_storage";kernel_type=Float32)
study_case!(rows,"serial";tasks=1)
study_case!(rows,"precision_128";bits=128)
study_case!(rows,"precision_512";bits=512)

for b in ((-3.,0.,3.),(-4.5,-3.,0.,3.,4.5))
    study_case!(rows,"matched_box_$(last(b))"; spatial_bounds=(b,b,b))
end
study_case!(rows,"extended_tail";N=24,bounds=(BOUNDS...,32768.),counts=(COUNTS...,10))
historical = Tuple(range(-4.,4.;length=7))
study_case!(rows,"historical_angstrom";spatial_bounds=(historical,historical,historical),
            modes=(:lumped,),bounds=(0.,20.,100.,800.),counts=32,
            cases=((1.,(0.,0.,0.),nothing),(4.,(0.,0.,0.),nothing)))

open(joinpath(outdir,"environment.txt"),"w") do io
    versioninfo(io)
    println(io,"Julia threads = ",Threads.nthreads(),", BLAS threads = ",BLAS.get_num_threads())
    println(io,"BLAS: ",BLAS.get_config())
end
println("Results in ",outdir)
