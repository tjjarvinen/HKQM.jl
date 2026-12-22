import HKQM
using InteractiveUtils: versioninfo
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using LinearAlgebra, Unitful, UnitfulAtomic, PolynomialBases, DelimitedFiles
using Statistics

BLAS.set_num_threads(1)
const OUTPUT = isempty(ARGS) ? mktempdir() : mkpath(ARGS[1])
const SELECT = length(ARGS) < 2 ? ("tail","smooth","sphere","cutoff","double","workspace") : Tuple(ARGS[2:end])
const AU = u"hartree"

function write_row(file, row)
    open(joinpath(OUTPUT,file),"a") do io
        writedlm(io,[Tuple(row)],',')
    end
end

function sample(grid,f)
    return QuantumState(grid,map(r -> f(r...),grid))
end

function boundary_max(state)
    a = state.psi
    return maximum(maximum(abs,selectdim(a,d,i)) for d in 1:3 for i in (1,size(a,d)))
end

function write_history(label,result)
    for h in result.history
        for (i,E) in enumerate(h.energies)
            write_row("history.csv",(label,h.iteration,i,ustrip(E),ustrip(h.shifts[i]),
                h.fallback[i],h.canonical,h.energy_change === nothing ? "" : ustrip(h.energy_change),
                something(h.overlap,""),ustrip(h.differential_residual),
                something(h.integral_residual,""),h.orthogonality,h.helmholtz_applications,h.seconds))
        end
    end
end

function measure_solve(label,grid,V,guesses,reference_energies,reference_groups;
                       setup_seconds, maxiter=200, kwargs...)
    H = HamiltonOperator(V)
    # Compile a representative sweep and diagnostics before measuring.
    eigensolve(H,guesses;maxiter=1,verbosity=0,kwargs...)
    measurement = @timed eigensolve(H,guesses;maxiter,verbosity=0,kwargs...)
    result = measurement.value
    d = result.diagnostics
    overlaps = fill(NaN,length(result.states))
    for (indices,reference_functions) in reference_groups
        states = [sample(grid,f) for f in reference_functions]
        orthonormalize!(states)
        S = [braket(a,b) for a in states,b in result.states[indices]]
        overlaps[indices] .= svdvals(S)
    end
    for (i,E) in enumerate(result.energies)
        ref = reference_energies[i]
        write_row("solver.csv",(label,grid.mass_matrix,i,ustrip(E),ref,ustrip(E)-ref,
            overlaps[i],boundary_max(result.states[i]),ustrip(d.differential_residuals[i]),
            d.integral_residuals[i],result.status,d.state_status[i],result.iterations,
            d.applications_per_state[i],d.orthogonality,setup_seconds,measurement.time,
            measurement.bytes,d.state_bytes,d.global_scratch_bytes,d.potential_workspace_bytes,
            Sys.maxrss()))
    end
    write_history(label,result)
    println(label," ",result)
    flush(stdout)
    return result
end

function component_times(label,grid,V,state)
    field = state.psi
    H = HamiltonOperatorFreeParticle()
    target = similar(field)
    setup = @timed LocalPotentialWorkspace(V,grid,field)
    ws = setup.value
    for (name,f) in (
            ("potential",()->apply_potential!(target,V,grid,field,ws)),
            ("kinetic",()->H*state),
            ("green_raw",()->apply_helmholtz!(target,field,grid,1.0;tail_correction=true)),
            ("projection",()->project_load!(target,grid)),
            ("orthogonalize",()->orthonormalize!([normalize(state)])))
        f()
        measurements = [@timed f() for _ in 1:3]
        write_row("components.csv",(label,name,median(x.time for x in measurements),
            median(x.bytes for x in measurements)))
    end
    write_row("components.csv",(label,"potential_setup",setup.time,setup.bytes))
end

function tail_study()
    rules = (
        "historical"=>default_auxiliary_grid(Float64;rule=:historical),
        "short"=>AuxiliaryGrid(Float64,(0,.125,.5,2,8,32,128), (20,18,18,16,12,10)),
        "segmented"=>default_auxiliary_grid(Float64),
        "extended"=>AuxiliaryGrid(Float64,(0,.08,.28,1,3,10,40,160,640,2560,10240,40960),
                                  (22,22,22,20,18,16,14,12,12,12,12))
    )
    axis = ElementGridVectorLobatto(ElementVector(-6u"bohr",0u"bohr",6u"bohr"),24)
    cases = (("smooth_wide",.6,(0.,0.,0.),nothing),
             ("smooth_narrow",1.3,(0.,0.,0.),nothing),
             ("smooth_wide",.6,(0.,0.,0.),.4),
             ("smooth_narrow",1.3,(0.,0.,0.),2.1),
             ("boundary",1.3,(5.8,0.,0.),nothing),
             ("boundary",1.3,(5.8,0.,0.),.4))
    reference = Dict()
    extended = ElementGridArray(axis,axis,axis;tgrid=last(last(rules)),mass_matrix=:exact)
    jump = map(r -> (r[1] >= 0 ? 1.0 : 0.0)*exp(-sum(abs2,r)),extended)
    function diagnostic(g,a,c,k,style,tail)
        isnothing(k) && return poisson_accuracy(g;alpha=a,center=c,arrays=true,
                                                mass_matrix=style,tail_correction=tail)
        return helmholtz_accuracy(g;alpha=a,center=c,k,arrays=true,
                                   mass_matrix=style,tail_correction=tail)
    end
    for style in (:exact,:lumped)
        for (label,a,c,k) in cases
            reference[label,k,style] = diagnostic(extended,a,c,k,style,false).data.numerical
        end
        reference["interface",nothing,style] = apply_poisson(extended,jump;mass_matrix=style)
    end
    for (rule,q) in rules
        timed = @timed ElementGridArray(axis,axis,axis;tgrid=q,mass_matrix=:exact)
        grid = rule == "extended" ? extended : timed.value
        for style in (:exact,:lumped), tail in (false,true)
            for (label,a,c,k) in cases
                diagnostic(grid,a,c,k,style,tail)
                result = diagnostic(grid,a,c,k,style,tail)
                m = result.metrics
                write_row("tail.csv",(rule,label,style,tail,a,something(k,"P"),last(grid.auxiliary_bounds),
                    length(q.nodes),m.max_absolute_error,m.relative_l2_error,m.integrated_error,
                    maximum(abs,result.data.numerical-reference[label,k,style]),
                    m.application_seconds,timed.time))
            end
            t = @timed apply_poisson(grid,jump;mass_matrix=style,tail_correction=tail)
            write_row("tail.csv",(rule,"interface",style,tail,"","P",last(grid.auxiliary_bounds),
                length(q.nodes),"","","",maximum(abs,t.value-reference["interface",nothing,style]),
                t.time,timed.time))
        end
        println("Tail study ",rule)
        flush(stdout)
    end
end

function smooth_case()
    halfbox = 10.
    setup = @timed ElementGridSymmetricBox(2halfbox*u"bohr",4,7;mass_matrix=:exact)
    g = setup.value
    κ,d = 1.,1.5
    ψ(x,y,z) = exp(-κ*sqrt(x*x+y*y+z*z+d*d))
    function V(x,y,z)
        r2 = x*x+y*y+z*z
        s = sqrt(r2+d*d)
        return -κ^2*d^2/(2s*s) - κ/2*(3/s-r2/s^3)
    end
    p = LocalPotential(V)
    initial = sample(g,(x,y,z)->exp(-.65*(x*x+y*y+z*z)))
    ref = [([1],[ψ])]
    measure_solve("smooth-fixed",g,p,[initial],[-.5],ref;setup_seconds=setup.time,
                  shift=-1,damping=.7,integral_cadence=10)
    measure_solve("smooth-tail",g,p,[initial],[-.5],ref;setup_seconds=setup.time,
                  shift=-1,damping=.7,tail_correction=true)
    measure_solve("smooth-direct",g,p,[initial],[-.5],ref;setup_seconds=setup.time,
                  shift=-1,damping=.7,update=:direct)
    narrow = sample(g,(x,y,z)->exp(-1.3*(x*x+y*y+z*z)))
    measure_solve("smooth-positive",g,p,[narrow],[-.5],ref;setup_seconds=setup.time,
                  shift=-1,damping=.7)
    component_times("smooth",g,p,initial)
end

function bisect(f,a,b)
    sign_a = sign(f(a))
    for _ in 1:56
        c = (a+b)/2
        if sign(f(c)) == sign_a
            a = c
        else
            b = c
        end
    end
    return (a+b)/2
end

spherical_j(ℓ,x) = iszero(x) ? (ℓ == 0 ? 1. : 0.) :
    ℓ == 0 ? sin(x)/x : sin(x)/x^2-cos(x)/x

function sphere_reference(R,V,ℓ)
    limit = R*sqrt(2V)
    function match(x)
        y = sqrt(limit^2-x^2)
        return ℓ == 0 ? x*cos(x)+y*sin(x) :
            x*spherical_j(0,x)+(y-y/(1+y))*spherical_j(1,x)
    end
    limits = range(.001,limit-1e-8;length=800)
    return [((x=bisect(match,a,b); x^2/(2R^2)-V))
            for (a,b) in zip(limits[1:end-1],limits[2:end]) if sign(match(a)) != sign(match(b))]
end

function sphere_orbital(E,R,V,ℓ,axis=1)
    k,kout = sqrt(2(V+E)),sqrt(-2E)
    function state(x,y,z)
        r = sqrt(x*x+y*y+z*z)
        radial = if r <= R
            spherical_j(ℓ,k*r)
        else
            extra = ℓ == 0 ? 1. : (1+1/(kout*r))/(1+1/(kout*R))
            spherical_j(ℓ,k*R)*exp(-kout*(r-R))*R/r*extra
        end
        return ℓ == 0 ? radial : iszero(r) ? zero(r) : radial*(x,y,z)[axis]/r
    end
end

function sphere_case()
    R,V = 2.2,3.
    setup = @timed ElementGridSymmetricBox(16u"bohr",4,7;mass_matrix=:exact)
    g = setup.value
    p = LocalPotential((x,y,z)->x*x+y*y+z*z<R^2 ? -V : 0.;quadrature=16)
    s = sphere_reference(R,V,0)
    ep = first(sphere_reference(R,V,1))
    s0 = sample(g,(x,y,z)->exp(-.35*(x*x+y*y+z*z)))
    s1 = sample(g,(x,y,z)->(x*x+y*y+z*z)*exp(-.35*(x*x+y*y+z*z)))
    ps = [sample(g,(x,y,z)->(x,y,z)[i]*exp(-.35*(x*x+y*y+z*z))) for i in 1:3]
    settings = (;setup_seconds=setup.time,shift=-1.5,damping=.65)
    refs = [([1],[sphere_orbital(s[1],R,V,0)]),
            (2:4,[sphere_orbital(ep,R,V,1,i) for i in 1:3])]
    measure_solve("sphere-multiplet",g,p,[s0;ps],[s[1];fill(ep,3)],refs;settings...)
    radial_refs = [([i],[sphere_orbital(s[i],R,V,0)]) for i in eachindex(s)]
    measure_solve("sphere-radial",g,p,[s0,s1],s,radial_refs;settings...,residual_tol=3e-6)
    measure_solve("sphere-radial-tight",g,p,[s0,s1],s,radial_refs;settings...)
    measure_solve("sphere-mixed",g,p,[s0+ps[1],s1+.4ps[2],ps[1]+ps[3],ps[2]+s0],
        [s[1];fill(ep,3)],refs;settings...)
end

function radial_reference(V,ℓ,h)
    r = collect(h:h:16-h)
    H = SymTridiagonal(h^-2 .+ ℓ*(ℓ+1)./(2r.^2) .+ V.(r),fill(-.5/h^2,length(r)-1))
    spectrum = eigen(H,1:1)
    return first(spectrum.values),r,vec(spectrum.vectors)
end

function radial_orbital(r,values,ℓ,axis=1)
    function state(x,y,z)
        radius = sqrt(x*x+y*y+z*z)
        if iszero(radius)
            return ℓ == 0 ? first(values)/first(r) : 0.
        end
        i = floor(Int,radius/first(r))
        i >= length(r) && return 0.
        low = iszero(i) ? 0. : values[i]
        high = values[i+1]
        radial = (low+(radius/first(r)-i)*(high-low))/radius
        return ℓ == 0 ? radial : radial*(x,y,z)[axis]/radius
    end
end

function cutoff_case()
    R,ω = 4.,.8
    radial(r) = r < R ? ω^2*(r*r-R^2)/2 : 0.
    refs = [radial_reference(radial,ℓ,.002) for ℓ in 0:1]
    for ℓ in 0:1
        e = first(radial_reference(radial,ℓ,.004))
        write_row("reference.csv",("cutoff","radial_energy",ℓ,refs[ℓ+1][1],e,abs(e-refs[ℓ+1][1])))
    end
    for style in (:exact,:lumped)
        setup = @timed ElementGridSymmetricBox(16u"bohr",4,7;mass_matrix=style)
        g = setup.value
        p = LocalPotential((x,y,z)->radial(sqrt(x*x+y*y+z*z)))
        guesses = [sample(g,(x,y,z)->(i == 0 ? 1 : (x,y,z)[i])*exp(-.4*(x*x+y*y+z*z)))
                   for i in 0:3]
        reference_groups = [([1],[radial_orbital(refs[1][2:3]...,0)]),
                            (2:4,[radial_orbital(refs[2][2:3]...,1,i) for i in 1:3])]
        measure_solve("cutoff-"*string(style),g,p,guesses,[refs[1][1];fill(refs[2][1],3)],
                      reference_groups;setup_seconds=setup.time,shift=-2,damping=.55)
    end
end

function discrete_reference(grid,f)
    # Independent explicitly assembled small generalized eigenproblem.
    # Matrix-free production code does not build these 3D matrices.
    Mx,My,Mz = grid.exact_mass
    Sx,Sy,Sz = grid.stiffness
    M = kron(Matrix(Mz),Matrix(My),Matrix(Mx))
    H = (kron(Matrix(Mz),Matrix(My),Matrix(Sx))+
         kron(Matrix(Mz),Matrix(Sy),Matrix(Mx))+
         kron(Matrix(Sz),Matrix(My),Matrix(Mx)))/2
    element_axes = [map(a.elements,HKQM.HelmholtzKernel.element_ranges(a)) do e,inds
        q = GaussLegendre(6)
        Q = PolynomialBases.interpolation_matrix(q.nodes,e.basis.nodes,e.basis.baryweights)
        (; inds,Q,r=q.nodes.*e.scaling.+e.shift,w=q.weights.*e.scaling)
    end for a in grid.elements]
    index = LinearIndices(size(grid))
    for (x,y,z) in Iterators.product(element_axes...)
        Q = kron(z.Q,y.Q,x.Q)
        W = vec([wx*wy*wz*f(rx,ry,rz) for (rx,wx) in zip(x.r,x.w),
                 (ry,wy) in zip(y.r,y.w), (rz,wz) in zip(z.r,z.w)])
        indices = vec(index[x.inds,y.inds,z.inds])
        H[indices,indices] .+= Q'*(W.*Q)
    end
    return eigen(Hermitian(H),Hermitian(M))
end

function double_case()
    setup = @timed ElementGridSymmetricBox(13u"bohr",3,5;mass_matrix=:exact)
    g = setup.value
    f(x,y,z) = -3.50exp(-((x-1.95)^2+y*y+z*z)/1.4) -
                3.47exp(-((x+1.95)^2+y*y+z*z)/1.4)
    V = LocalPotential(f)
    reference = discrete_reference(g,f)
    first_two = reference.values[1:2]
    guesses = [sample(g,(x,y,z)->exp(-.7*((x-center)^2+y*y+z*z))) for center in (-1.6,1.4)]
    for (label,rotation,shift_strategy,update) in (
        ("fixed-final",:final,:fixed,:residual),
        ("fixed-each",:each_iteration,:fixed,:residual),
        ("fixed-periodic",:periodic,:fixed,:residual),
        ("adaptive-final",:final,:adaptive,:residual),
        ("orbital-each",:each_iteration,:orbital,:residual),
        ("fixed-direct",:final,:fixed,:direct))
        result = measure_solve("double-"*label,g,V,guesses,first_two,[];
                               setup_seconds=setup.time,shift=-1.5,damping=.7,
                               rotation,shift_strategy,update)
        S = [braket(QuantumState(g,reshape(reference.vectors[:,i],size(g))),s)
             for i in 1:2,s in result.states]
        for (i,value) in enumerate(svdvals(S))
            write_row("reference.csv",("double-"*label,"subspace_overlap",i,value,"",""))
        end
    end
end

function workspace_study()
    q = AuxiliaryGrid(Float64,(0.,1.,4.),3)
    for count in (1,3,5)
        grid = ElementGridSymmetricBox(12.,count,8;mass_matrix=:exact,tgrid=q)
        psi = sample(grid,(x,y,z)->exp(-(x*x+y*y+z*z)))
        dst = similar(psi.psi)
        for batch in (1,3)
            V = LocalPotential((x,y,z)->cos(x)*exp(-y*y-z*z);batch_size=batch)
            ws = LocalPotentialWorkspace(V,grid,psi.psi)
            apply() = apply_potential!(dst,V,grid,psi.psi,ws)
            apply()
            results = [@timed apply() for _ in 1:3]
            write_row("workspace.csv",(size(grid,1),count,batch,ws.bytes,sizeof(ws.projection),
                median(r.bytes for r in results),median(r.time for r in results)))
        end
    end
end

for (name,header) in (
    ("solver.csv","case,mass,state,ritz_Ha,reference_Ha,error_Ha,overlap_sv,boundary_max,diff_Ha,integral,status,state_status,sweeps,green_state,orthogonality,setup_s,solver_s,allocated_bytes,state_bytes,shared_scratch_bytes,potential_payload_bytes,process_maxrss_bytes"),
    ("history.csv","case,sweep,state,energy_Ha,shift_Ha,fallback,canonical,change_Ha,subspace,diff_block_Ha,integral_block,orthogonality,green_total,sweep_s"),
    ("tail.csv","rule,source,mass,tail,alpha,k,cutoff,nodes,max_analytic_error,l2_analytic_error,overlap_analytic_error,max_difference_extended,apply_s,setup_s"),
    ("components.csv","case,component,median_s,allocated_bytes"),
    ("reference.csv","case,quantity,index,value,check,absolute_difference"),
    ("workspace.csv","points_per_axis,elements_per_axis,batch_size,local_payload_bytes,projection_bytes,application_allocated_bytes,application_s"))
    open(joinpath(OUTPUT,name),"w") do io
        println(io,header)
    end
end
open(joinpath(OUTPUT,"environment.txt"),"w") do io
    println(io,"Julia ",VERSION,", threads ",Threads.nthreads(),", BLAS threads ",BLAS.get_num_threads())
    println(io,Sys.CPU_NAME," ",Sys.ARCH," ",Sys.KERNEL)
    println(io,BLAS.get_config())
    versioninfo(io)
end
for case in SELECT
    fn = Dict("tail"=>tail_study,"smooth"=>smooth_case,"sphere"=>sphere_case,
              "cutoff"=>cutoff_case,"double"=>double_case,"workspace"=>workspace_study)[case]
    fn()
end
