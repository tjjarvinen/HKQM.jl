using LinearAlgebra
include("../development/examples/magnetic-models.jl")

const MH = HKQM.HelmholtzKernel
const MQ = HKQM.QuantumSystem
const OUT = get(ENV,"HKQM_M7_OUTPUT",joinpath(@__DIR__,"milestone7-results"))
const DIR = (0.,0.,1.)
const EUNIT = u"hartree"
const XIUNIT = ATOMIC_CURRENT*(1u"bohr")^4/ATOMIC_MAGNETIC_FIELD
include("../test/milestone6-device.jl")

function timed(f,result_grid)
    synchronise() = MQ.KernelAbstractions.synchronize(MQ.KernelAbstractions.get_backend(result_grid.weights))
    synchronise()
    sample = @timed begin
        result = f()
        synchronise()
        result
    end
    return sample.value,(; seconds=sample.time,host_allocated_bytes=sample.bytes)
end

energy(r::EigensolveResult) = ustrip(EUNIT,only(r.energies))
energy(r) = ustrip(EUNIT,r.energy.total)
residual(r::EigensolveResult) = ustrip(EUNIT,only(r.diagnostics.differential_residuals))
residual(r) = ustrip(EUNIT,r.diagnostics.residual)

function field_error(a,b)
    return sqrt(sum(real(MH.metric_dot(a.grid,u-v,u-v)) for (u,v) in zip(a.components,b.components)))
end

function study(io,grid,h,seeds,method,xc;opts,counts=(5,10,20,40,80))
    solve(H,initial) = method === :schrodinger ? eigensolve(H,initial;opts...) :
        method === :hf ? rhf(H,initial;opts...) : dft(H,initial;functional=xc,opts...)
    initial_states(s::EigensolveResult) = s.states
    initial_states(s) = s.occupied
    fmt(s) = (; s.status,s.iterations,energy=energy(s),residual=residual(s))
    ref,cold = timed(()->solve(h,seeds),grid)
    ref,warm = timed(()->solve(h,seeds),grid)
    println(io,(; method,metric=grid.mass_matrix,T=eltype(grid.weights),dims=size(grid),
                 opts,stage=:reference,result=fmt(ref),cold,warm))
    ref.converged || return
    T = eltype(grid.weights)
    hfield(t;origin=(0,0,0)) = MagneticHamiltonian(h,grid,
        uniform_vector_potential(T(t).*T.(DIR);origin))
    f = hfield(.1)
    finite,cold = timed(()->solve(f,initial_states(ref)),grid)
    finite,warm = timed(()->solve(f,initial_states(ref)),grid)
    println(io,(; method,stage=:finite,B=.1,result=fmt(finite),cold,warm))
    finite.converged || return
    state = first(initial_states(finite))
    op() = f*state
    j() = current_density(f,finite)
    _,action_cold = timed(op,grid)
    _,action_warm = timed(op,grid)
    _,current_cold = timed(j,grid)
    _,current_warm = timed(j,grid)
    println(io,(; method,stage=:operators,action_cold,action_warm,current_cold,current_warm))
    differences = map((.02,.01,.004)) do δ
        a,b = hfield(δ),hfield(-δ)
        x,y = solve(a,initial_states(ref)),solve(b,initial_states(ref))
        derivative = combine_currents((current_density(a,x),current_density(b,y)),(1/(2δ),-1/(2δ)))
        curvature = -(energy(x)+energy(y)-2energy(ref))/δ^2
        println(io,(; method,stage=:finite_difference,δ,positive=fmt(x),negative=fmt(y),curvature))
        return derivative
    end
    if !isnothing(xc)
        meta = xc_metadata(xc)
        println(io,(; method,stage=:xc,meta.mode,meta.library_version))
        if !all(c -> 2 in c.derivatives,meta.components)
            println(io,(; method,stage=:response,status=:xc_second_derivatives_unavailable))
            return
        end
    end
    response(n) = uniform_magnetic_response(h,ref;direction=DIR,iterations=n,
        shift=opts.shift,damping=opts.damping,functional=xc,reference_tol=opts.residual_tol*2)
    _,cold = timed(()->response(first(counts)),grid)
    println(io,(; method,stage=:response_cold,iterations=first(counts),cold))
    old_j = old_tangent = nothing
    for n in counts
        r,measurement = timed(()->response(n),grid)
        j = current_response(r)
        tangent = response_states(r)
        tangent_change = isnothing(old_tangent) ? nothing :
            sqrt(sum(real(braket(u-v,u-v)) for (u,v) in zip(tangent,old_tangent)))
        change = isnothing(old_j) ? nothing : field_error(j,old_j)
        println(io,(; method,stage=:response,sweep=last(r.history),measurement,change,tangent_change,
            xi_zz=ustrip(magnetizability(r)[3]/XIUNIT),divergence=current_continuity(j).l2,
            flux=current_flux(j,2,2;elements=(2:2,1:2)),fd_errors=map(x -> field_error(j,x),differences)))
        old_j,old_tangent = j,tangent
    end
end

function harmonic_study(io)
    ω = (.85,1.22,1.)
    for (radius,order) in ((4,6),(5,8),(5,10),(6,9))
        grid = magnetic_model_grid(;radius,order)
        h,seeds = harmonic_model(grid,ω)
        opts = (;shift=-8.,damping=.35,maxiter=800,verbosity=0,residual_tol=2e-8,
                energy_tol=nothing,overlap_tol=nothing)
        ref = eigensolve(h,seeds;opts...)
        runs = map(((0.,0.,0.),(.45,-.28,.2))) do origin
            m = MagneticHamiltonian(h,grid,uniform_vector_potential(.12 .*DIR;origin))
            result = eigensolve(m,ref.states;opts...)
            j = current_density(m,result)
            return (;result,j)
        end
        a,b = runs
        exact = sqrt((ω[1]+ω[2])^2+.12^2)/2 + ω[3]/2-5
        println(io,(;model=:anisotropic_harmonic,radius,order,reference=ref.status,
                     centered=a.result.status,displaced=b.result.status,
                     centered_energy_error=energy(a.result)-exact,
                     gauge_energy_error=energy(a.result)-energy(b.result),
                     gauge_current_error=field_error(a.j,b.j),continuity=current_continuity(a.j)))
    end
end

function main()
    mkpath(OUT)
    backend = "--amdgpu" in ARGS ? "amdgpu" : "--cuda" in ARGS ? "cuda" : "cpu"
    mode = "--staged-xc" in ARGS ? "-staged" : ""
    open(joinpath(OUT,backend*mode*".log"),"w") do io
        println(io,(; julia=VERSION,cpu=Sys.CPU_NAME,device=m6_device_info,
                     threads=Threads.nthreads(),blas_threads=BLAS.get_num_threads(),
                     libxc_jl=Base.pkgversion(MQ.Libxc),kernel_abstractions=Base.pkgversion(MQ.KernelAbstractions)))
        for (T,metric) in ((Float64,:exact),(Float32,:lumped))
            grid = magnetic_model_grid(;radius=4,order=5,T,metric,storage=m6_storage)
            opts = (;shift=T(-5),damping=T(.7),maxiter=500,verbosity=0,
                    residual_tol=T === Float64 ? 1e-8 : 4f-5,
                    energy_tol=nothing,overlap_tol=nothing)
            for method in (T === Float64 ? (:schrodinger,:hf,:lda,:pbe,:pbe0,:two_center) : (:schrodinger,:hf))
                h = method === :two_center ?
                    gaussian_well(grid;centers=((-1.,0.,0.),(1.,0.,0.)),depth=4,
                                  exponents=(.65,.42,.55)) : gaussian_well(grid)
                s = gaussian_orbitals(grid,(CartesianGaussian((0,0,0),1),))
                xc = if method in (:schrodinger,:hf,:two_center)
                    nothing
                elseif m6_storage === Array
                    XCFunctional(method)
                else
                    host,device = m6_functionals(method)
                    close(host)
                    device
                end
                if method === :two_center
                    println(io,"Two-centre Gaussian well at x = ±1 bohr")
                end
                study(io,grid,h,s,method === :two_center ? :hf : method,xc;opts)
                isnothing(xc) || close(xc)
                flush(io)
            end
        end
        m6_storage === Array && harmonic_study(io)
    end
end

main()
