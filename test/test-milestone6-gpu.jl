using Test
import HKQM
using HKQM: UnitfulAtomic, @u_str, ustrip
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using LinearAlgebra
isdefined(@__MODULE__,:M6H) || include("milestone6-fixtures.jl")
include("milestone6-device.jl")

const M6FD = M6Q.ForwardDiff
m6_resident(a) = !M6H.on_cpu(a)

@testset "Milestone 6 GPU numerical operators ($m6_device_info)" begin
    m6_transform(m6_storage)
    for T in (Float32,Float64), metric in (:exact,:lumped)
        cpu = m6_grid(;T,metric)
        gpu = m6_grid(m6_storage;T,metric)
        @test m6_resident(gpu.weights)
        @test all(k -> m6_resident(k.Tmat),gpu.Ttensor)
        coords(r) = Complex{T}(exp(-sum(abs2,r)/3),0.03*r[1])
        x = M6H.sample_grid(coords,cpu)
        y = m6_storage(x)
        @test eltype(y) === Complex{T}
        tol = T === Float32 ? 3f-5 : 2e-12
        for apply in (apply_poisson,(g,f;kw...) -> apply_helmholtz(g,f,T(.4);kw...))
            workspace = GreenWorkspace(gpu,y)
            for _ in 1:2
                u = apply(gpu,y;workspace)
                @test m6_resident(u)
                @test Array(u) ≈ apply(cpu,x) rtol=tol
            end
        end
        for f in (derivative_x,derivative_y,derivative_z,laplacian)
            @test Array(f(gpu,y)) ≈ f(cpu,x) rtol=tol
        end
        out = similar(y)
        scratch = M6H.tensor_scratch(y,eltype(y))
        M6H.metric_action!(out,gpu,y,scratch)
        project_load!(out,gpu;scratch=first(scratch))
        @test Array(out) ≈ x rtol=tol
        a,b = QuantumState(cpu,x),QuantumState(gpu,y)
        @test braket(b,b) ≈ braket(a,a) rtol=tol
        @test integrate(gpu,y) ≈ integrate(cpu,x) rtol=tol
        V = LocalPotential((x,y,z) -> T(-exp(-x*x-y*y-z*z));batch_size=2)
        @test Array((V*b).psi) ≈ (V*a).psi rtol=tol
        @test Array((V*b).psi) ≈ (V*a).psi rtol=tol
        for accuracy in (poisson_accuracy,(g;kw...) -> helmholtz_accuracy(g;k=T(.4),kw...))
            g = accuracy(gpu;source_type=T)
            c = accuracy(cpu;source_type=T)
            @test g.metrics.relative_l2_error ≈ c.metrics.relative_l2_error atol=tol
            @test g.metrics.integrated_value ≈ c.metrics.integrated_value rtol=tol
        end
        if T === Float64
            tangent(g,f,k) = real(integrate(g,apply_helmholtz(g,f,k)))
            d = M6FD.derivative(k -> tangent(gpu,y,k),.4)
            @test d ≈ M6FD.derivative(k -> tangent(cpu,x,k),.4) rtol=2e-10
            @test d ≈ (tangent(cpu,x,.40001)-tangent(cpu,x,.39999))/2e-5 rtol=2e-8
        end
    end
end

@testset "Milestone 6 GPU XC mode and occupied variation" begin
    r = Float32[.14 .28; .72 1.1]
    s = Float32[.02 .17; .25 .09]
    for id in (:lda,:pbe,:kt2,:pbe0,:b3lyp)
        cpu,gpu = m6_functionals(id)
        @test xc_metadata(gpu).mode === ("--staged-xc" in ARGS ? :staged : :native)
        for order in 0:3
            supported(f) = all(c -> order in c.derivatives,xc_metadata(f).components)
            if supported(cpu) && supported(gpu)
                host = evaluate_xc(cpu,r;sigma=s,derivatives=order)
                for _ in 1:2
                    result = evaluate_xc(gpu,m6_storage(r);sigma=m6_storage(s),derivatives=order)
                    @test all(m6_resident,result)
                    @test all(a -> eltype(a) === Float32,result)
                    @test all(k -> Array(result[k]) ≈ host[k],keys(host))
                end
            elseif !supported(gpu)
                @info "XC order unavailable in selected GPU route" id order
                @test_throws ArgumentError evaluate_xc(gpu,m6_storage(r);sigma=m6_storage(s),derivatives=order)
            else
                @info "XC order unavailable in the matched CPU build" id order
            end
        end
        close(cpu)
        close(gpu)
    end
    @test_throws ArgumentError evaluate_xc(XCFunctional(:lda),m6_storage(r))
    cpu_xc,gpu_xc = m6_functionals(:pbe)
    for metric in (:lumped,:exact)
        cpu,gpu = m6_grid(;metric),m6_grid(m6_storage;metric)
        a = M6H.sample_grid(r -> complex(.43+.08*r[1],.17+.02*r[3]),cpu)
        b = M6H.sample_grid(r -> complex(.2+.015*r[2],-.03-.025*r[1]),cpu)
        function run(grid,x,y,f,ε)
            ψ = QuantumState(grid,x .+ ε.*y)
            return ustrip(u"hartree",xc_energy(f,ψ;batch_size=3))
        end
        x,y = m6_storage(a),m6_storage(b)
        ψ,δ = QuantumState(gpu,x),QuantumState(gpu,y)
        op = xc_operator(gpu_xc,ψ;batch_size=2)
        w = ustrip(u"hartree",braket(δ,op*ψ))
        @test w ≈ conj(ustrip(u"hartree",braket(ψ,op*δ))) atol=2e-12
        @test run(gpu,x,y,gpu_xc,0.) ≈ run(cpu,a,b,cpu_xc,0.) atol=2e-12
        d = M6FD.derivative(t -> run(gpu,x,y,gpu_xc,t),0.)
        @test d ≈ 4real(w) atol=2e-11
        @test d ≈ M6FD.derivative(t -> run(cpu,a,b,cpu_xc,t),0.) atol=2e-11
        @test d ≈ (run(gpu,x,y,gpu_xc,1e-5)-run(gpu,x,y,gpu_xc,-1e-5))/2e-5 rtol=2e-7
        @test xc_energy(gpu_xc,im*ψ;batch_size=1) ≈ xc_energy(gpu_xc,ψ;batch_size=3)
        function action_derivative(grid,x,y,f,t)
            frozen = QuantumState(grid,x .+ t.*y)
            trial = QuantumState(grid,y)
            return real(ustrip(u"hartree",braket(trial,xc_operator(f,frozen;batch_size=2)*trial)))
        end
        a_gpu(t) = action_derivative(gpu,x,y,gpu_xc,t)
        a_cpu(t) = action_derivative(cpu,a,b,cpu_xc,t)
        ad = M6FD.derivative(a_gpu,0.)
        @test ad ≈ M6FD.derivative(a_cpu,0.) atol=2e-11
        @test ad ≈ (a_cpu(1e-5)-a_cpu(-1e-5))/2e-5 rtol=2e-7
    end
    close(cpu_xc)
    close(gpu_xc)
end

@testset "Milestone 6 GPU Schrödinger, HF and hybrid DFT" begin
    function paired_grid(storage)
        axis = ElementGridVectorLobatto(ElementVector(-4u"bohr",0u"bohr",4u"bohr"),4)
        aux = AuxiliaryGrid(Float64,(0,.5,2,8,32),(8,8,8,8))
        return ElementGridArray(axis,axis,axis;array_type=storage,tgrid=aux,
                                mass_matrix=:exact,tail_correction=true)
    end
    cpu,gpu = paired_grid(Array),paired_grid(m6_storage)
    V(x,y,z) = -6exp(-(.25x*x+.7y*y+.9z*z))
    H = HamiltonOperator(LocalPotential(V;quadrature=6))
    function start(grid)
        a = M6H.sample_grid(r -> exp(-sum(abs2,r)/4),grid)
        b = M6H.sample_grid(r -> r[1]*exp(-sum(abs2,r)/4),grid)
        return QuantumState(grid,a),QuantumState(grid,b)
    end
    sc,sg = start(cpu),start(gpu)
    eigopts = (; shift=-2.,damping=.7,verbosity=0,maxiter=750,
               energy_tol=nothing,overlap_tol=nothing,residual_tol=5e-6)
    ce,ge = eigensolve(H,sc;eigopts...),eigensolve(H,sg;eigopts...)
    @test ce.converged && ge.converged
    @test ustrip.(u"hartree",ge.energies) ≈ ustrip.(u"hartree",ce.energies) atol=2e-8
    for (i,s) in enumerate(ge.states), (j,t) in enumerate(ge.states)
        @test m6_resident(s.psi)
        @test braket(s,t) ≈ (i == j ? 1 : 0) atol=2e-12
    end
    sd_c,sd_g = SlaterDeterminant(first(sc)),SlaterDeterminant(first(sg))
    hc,hg = hf_energy_components(H,sd_c),hf_energy_components(H,sd_g)
    @test all(k -> hg[k] ≈ hc[k],keys(hc))
    @test Array((fock_operator(H,sd_g)*first(sg)).psi) ≈ (fock_operator(H,sd_c)*first(sc)).psi

    function fixed_energy(state,t)
        grid = M6Q.get_elementgrid(state)
        x = state.psi
        perturb = QuantumState(grid,x .* (1+t[1] + im*t[2]) .+ t[1].*abs2.(x))
        sd = SlaterDeterminant(perturb)
        return ustrip(u"hartree",hf_energy_components(H,sd).total)
    end
    point = [.02,.1]
    gc = M6FD.gradient(t -> fixed_energy(first(sc),t),point)
    gg = M6FD.gradient(t -> fixed_energy(first(sg),t),point)
    @test gg ≈ gc atol=2e-9
    for i in eachindex(point)
        e = [i == j ? 1e-5 : 0. for j in eachindex(point)]
        @test gg[i] ≈ (fixed_energy(first(sc),point+e)-fixed_energy(first(sc),point-e))/2e-5 atol=2e-8
    end

    for strategy in (:orbital_residual,:nested_scf)
        options = merge(eigopts,(; strategy,inner_options=(;residual_tol=1e-6,maxiter=1000)))
        c,g = rhf(H,sd_c;options...),rhf(H,sd_g;options...)
        @test c.converged && g.converged
        @test m6_resident(only(g.occupied).psi)
        @test ustrip(u"hartree",g.energy.total) ≈ ustrip(u"hartree",c.energy.total) atol=2e-8
        @test g.diagnostics.residual <= 5e-6u"hartree"
    end
    for id in (:lda,:pbe,:pbe0)
        xc_c,xc_g = m6_functionals(id)
        c = dft(H,sd_c;functional=xc_c,xc_batch_size=3,eigopts...)
        g = dft(H,sd_g;functional=xc_g,xc_batch_size=3,eigopts...)
        @test c.converged && g.converged
        @test m6_resident(only(g.occupied).psi)
        for key in keys(c.energy)
            isnothing(c.energy[key]) ? (@test isnothing(g.energy[key])) :
                (@test ustrip(u"hartree",g.energy[key]) ≈ ustrip(u"hartree",c.energy[key]) atol=2e-8)
        end
        @test g.diagnostics.residual <= 5e-6u"hartree"
        close(xc_c)
        close(xc_g)
    end
end
