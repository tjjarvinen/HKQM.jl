using HKQM.HelmholtzKernel, HKQM.QuantumSystem
import HKQM.QuantumSystem as QS
using LinearAlgebra, Unitful, UnitfulAtomic, DelimitedFiles
using InteractiveUtils: versioninfo
using Pkg

BLAS.set_num_threads(1)
const OUTPUT = isempty(ARGS) ? mktempdir() : mkpath(ARGS[1])
const SYSTEMS = length(ARGS) < 2 || ARGS[2] == "all" ? (:two,:anisotropic,:double) :
                Tuple(Symbol.(split(ARGS[2],',')))
const MASSES = length(ARGS) < 3 || ARGS[3] == "all" ? (:exact,:lumped) :
               Tuple(Symbol.(split(ARGS[3],',')))
const STRATEGIES = length(ARGS) < 4 || ARGS[4] == "all" ? (:orbital_residual,:nested_scf) :
                   Tuple(Symbol.(split(ARGS[4],',')))
const AU = u"hartree"
au(x) = ustrip(AU,x)
optional(x) = isnothing(x) ? "" : x
energy_columns(e) = au.((e.total,e.kinetic,e.external,e.hartree,e.exchange,e.trace))
function write_row(file,row;mode="a")
    open(joinpath(OUTPUT,file),mode) do io
        writedlm(io,[Tuple(row)],',')
    end
end

function model(system)
    if system === :double
        f(x,y,z) = -5.7exp(-(.65(x+1.9)^2+.65y*y+.75z*z)) -
                    5.3exp(-(.75(x-1.6)^2+.75(y-.27)^2+.65z*z))
        return f,((x,y,z)->exp(-.65*((x+1.9)^2+y*y+z*z)),
                  (x,y,z)->exp(-.65*((x-1.6)^2+(y-.27)^2+z*z)))
    end
    system in (:two,:anisotropic) || error("unknown benchmark case $system")
    depth = system === :anisotropic ? 11.0 : 6.0
    well(x,y,z) = -depth*exp(-(.25x*x+.7y*y+.9z*z))
    ground(x,y,z) = exp(-(.5x*x+.75y*y+.8z*z))
    excited(x,y,z) = x*ground(x,y,z)
    return well,(system === :two ? (ground,) : (ground,excited))
end

function boundary_max(occupied)
    maximum(maximum(abs,selectdim(s.psi,d,i)) for s in occupied for d in 1:3
            for i in (1,size(s.psi,d)))
end

function differences(grid,a,b)
    overlap = [braket(l,r) for l in a,r in b]
    d = 2 .* (density_operator(a).vals-density_operator(b).vals)
    s = QuantumState(grid,d)
    return (last(svdvals(overlap)),norm(s))
end

function measure(system,mass,strategy,h,start,grid,setup,inner_tol)
    common = (; strategy,shift=-4.0,damping=.7,verbosity=0,maxiter=1000,
              residual_tol=2e-6,energy_tol=1e-8,overlap_tol=1e-6,
              inner_options=(;residual_tol=inner_tol,maxiter=1200))
    rhf(h,start;merge(common,(;maxiter=1))...)
    measurement = @timed rhf(h,start;common...)
    r = measurement.value
    d = r.diagnostics
    counts = d.applications
    id = (system,mass,strategy,inner_tol)
    write_row("solver.csv",(id...,r.status,r.iterations,sum((i.iterations for i in d.inner_history);init=0),
        count(i -> i.status !== :converged,d.inner_history),
        energy_columns(r.energy)...,join(au.(r.energies),'|'),au(d.residual),d.orthogonality,
        d.electrons,boundary_max(r.occupied),values(counts)...,d.diagnostic_calls,setup,measurement.time,
        measurement.bytes,Sys.maxrss(),d.state_bytes,d.workspace_bytes,d.fock_seconds,d.inner_seconds))
    for k in r.history
        write_row("history.csv",(id...,k.iteration,au(k.energy.total),optional(au_or_nothing(k.energy_change)),
            optional(k.overlap),au(k.residual),k.orthogonality,k.electrons,values(k.applications)...,k.seconds))
    end
    println(join(id," "), " ",r," / ",d.residual)
    flush(stdout)
    return r
end
au_or_nothing(x) = isnothing(x) ? nothing : au(x)

function main()
    output = (
        "solver.csv" => "system mass strategy inner_tol status sweeps inner_sweeps inner_failures total kinetic external hartree exchange trace occupied residual orthogonality electrons boundary hartree_calls occupied_exchange trial_exchange helmholtz inner_helmholtz diagnostic_calls setup_s warmed_s allocated_bytes peak_rss_bytes state_bytes workspace_bytes fock_setup_s inner_s",
        "history.csv" => "system mass strategy inner_tol sweep total energy_change overlap_change residual orthogonality electrons hartree_calls occupied_exchange trial_exchange helmholtz inner_helmholtz elapsed_s",
        "comparison.csv" => "system comparison status_a status_b energy_difference min_overlap density_difference",
        "cross-evaluation.csv" => "system strategy status_exact status_lumped native_lumped transferred_exact native_exact functional_difference state_difference min_overlap density_difference",
        "initialization.csv" => "system mass status sweeps helmholtz diagnostic_helmholtz seconds residual")
    for (file,columns) in output
        write_row(file,split(columns);mode="w")
    end
    open(joinpath(OUTPUT,"environment.txt"),"w") do io
        versioninfo(io)
        println(io,"Julia threads = ",Threads.nthreads(),", BLAS threads = ",BLAS.get_num_threads())
        println(io,"Arguments = ",ARGS)
        Pkg.status(;io)
    end
    for system in SYSTEMS
        f,seeds = model(system)
        solved = Dict()
        for mass_matrix in MASSES
            ElementGridSymmetricBox(12u"bohr",2,6;mass_matrix)
            setup = @timed ElementGridSymmetricBox(12u"bohr",2,6;mass_matrix)
            grid = setup.value
            h = HamiltonOperator(LocalPotential(f))
            start = SlaterDeterminant([QuantumState(grid,map(r -> seed(r...),grid)) for seed in seeds])
            for strategy in STRATEGIES
                solved[(mass_matrix,strategy)] = measure(system,mass_matrix,strategy,h,start,grid,setup.time,1e-7)
            end
            if system === :two && mass_matrix === :exact && :nested_scf in STRATEGIES
                tight = solved[(:exact,:nested_scf)]
                loose = measure(system,mass_matrix,:nested_scf,h,start,grid,setup.time,1e-6)
                write_row("comparison.csv",(system,:inner_tolerance,tight.status,loose.status,
                    au(loose.energy.total-tight.energy.total),differences(grid,tight.occupied,loose.occupied)...))
                initial = rhf(h,2;grid,shift=-4.0,damping=.7,verbosity=0,residual_tol=2e-6)
                d = initial.diagnostics.initialization
                write_row("initialization.csv",(system,mass_matrix,initial.status,d.iterations,
                          d.helmholtz,d.diagnostic_helmholtz,d.seconds,au(initial.diagnostics.residual)))
            end
            if all(s -> haskey(solved,(mass_matrix,s)),(:orbital_residual,:nested_scf))
                a,b = (solved[(mass_matrix,s)] for s in (:orbital_residual,:nested_scf))
                write_row("comparison.csv",(system,mass_matrix,a.status,b.status,
                    au(b.energy.total-a.energy.total),differences(grid,a.occupied,b.occupied)...))
            end
        end
        for strategy in STRATEGIES
            all(m -> haskey(solved,(m,strategy)),(:exact,:lumped)) || continue
            exact,lumped = (solved[(m,strategy)] for m in (:exact,:lumped))
            grid = QS.get_elementgrid(exact.occupied[1])
            source = QS.get_elementgrid(lumped.occupied[1])
            grid.r == source.r && unit(grid) == unit(source) ||
                error("cross-evaluation requires identical physical nodes")
            transferred = SlaterDeterminant([QuantumState(grid,s.psi) for s in lumped.occupied])
            E = hf_energy_components(HamiltonOperator(LocalPotential(f)),transferred)
            write_row("cross-evaluation.csv",(system,strategy,exact.status,lumped.status,
                au(lumped.energy.total),au(E.total),au(exact.energy.total),
                au(E.total-lumped.energy.total),au(E.total-exact.energy.total),
                differences(grid,exact.occupied,transferred)...))
        end
    end
end

main()
