import HKQM
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using AtomsBase, ForwardDiff, LinearAlgebra, QuadGK, SpecialFunctions, Unitful, UnitfulAtomic
using FastGaussQuadrature: gausslegendre

m4_atom(symbol,point=(0.,0.,0.)) = Atom(symbol,collect(point).*u"bohr")
m4_system(atoms...) = isolated_system(collect(atoms))

# Only the public structural accessors are needed.
struct M4Geometry{Z,R} <: AtomsBase.AbstractSystem{3}
    numbers::Z
    positions::R
    periodic::NTuple{3,Bool}
end
Base.length(s::M4Geometry) = length(s.numbers)
AtomsBase.periodicity(s::M4Geometry) = s.periodic
AtomsBase.position(s::M4Geometry,i::Int) = s.positions[i]
AtomsBase.atomic_number(s::M4Geometry,i::Int) = s.numbers[i]

@testset "Isolated geometry, occupation and point repulsion" begin
    u = u"bohr"
    r = [(0.,0.,-.7).*u,(0.,0.,.7).*u]
    h2 = M4Geometry((1,1),r,(false,false,false))
    translated = m4_system(m4_atom(:H,(2.,-3.,-.7)),m4_atom(:H,(2.,-3.,.7)))
    v = NuclearPotential(h2,Harrison(c=.3u);by_element=Dict(1=>Harrison(c=.2)),
                         by_atom=Dict(2=>GaussianNucleus(c=.1)))
    @test v.nuclei[1].radial.c == .2
    @test v.nuclei[2].index == 2 && v.nuclei[2].radial.c == .1
    @test nuclear_repulsion(v) ≈ nuclear_repulsion(translated) ≈ (1/1.4)u"hartree"
    h2_ang = M4Geometry((1,1),[uconvert.(u"Å",x) for x in r],(false,false,false))
    @test nuclear_repulsion(h2_ang) ≈ nuclear_repulsion(h2)
    @test NuclearPotential(h2_ang,Harrison(c=.3))(1.,2.,3.) ≈ NuclearPotential(h2,Harrison(c=.3))(1.,2.,3.)
    helium = m4_system(m4_atom(:He))
    @test iszero(nuclear_repulsion(helium))
    @test electronic_configuration(m4_system(m4_atom(:H))).occupation == 1
    @test electronic_configuration(helium;charge=1).electron_count == 1
    @test electronic_configuration(helium).occupation == 2
    @test electronic_configuration(h2;charge=1,electron_count=1).occupied_count == 1
    @test electronic_configuration(h2;electron_count=1).electron_model === :explicit_electron_count
    @test electronic_configuration(h2;electron_count=1).charge == 0
    @test electronic_configuration(m4_system(m4_atom(:He),m4_atom(:H,(0.,0.,1.)));charge=1).electron_count == 2
    @test_throws ArgumentError electronic_configuration(h2;charge=-1)
    @test_throws ArgumentError electronic_configuration(h2;charge=2)
    @test_throws ArgumentError electronic_configuration(h2;charge=1.0)
    @test_throws ArgumentError electronic_configuration(h2;charge=0,electron_count=1)
    @test_throws ArgumentError NuclearPotential(M4Geometry((1,1),r,(true,false,false)),Gygi(a=2))
    @test_throws ArgumentError NuclearPotential(M4Geometry((0,1),r,(false,false,false)),Gygi(a=2))
    @test_throws ArgumentError NuclearPotential(M4Geometry((1,1),[r[1],r[1]],(false,false,false)),Gygi(a=2))
    @test_throws ArgumentError NuclearPotential(M4Geometry((1,),(missing,),(false,false,false)),Gygi(a=2))
    @test_throws ArgumentError NuclearPotential(M4Geometry((1,),(zeros(3),),(false,false,false)),Gygi(a=2))
    @test_throws ArgumentError NuclearPotential(h2,Harrison(c=.3);by_atom=Dict(3=>Harrison(c=.1)))
    @test_throws ArgumentError NuclearPotential(h2,Harrison(c=.3);by_element=Dict(2=>Harrison(c=.1)))
    grid = ElementGridSymmetricBox(1.0u,2,4)
    ψ = QuantumState(grid,map(_ -> 1.,grid))
    @test_throws ArgumentError LocalPotential(v)*ψ
    @test_throws ArgumentError electronic_structure(translated;grid,nuclear_potential=v)
    @test_throws ArgumentError rhf(helium;grid,nuclear_potential=Gygi(a=2),charge=1)
    trimer = m4_system(m4_atom(:He),m4_atom(:H,(0.,0.,2.)),m4_atom(:H,(0.,0.,4.)))
    @test nuclear_repulsion(trimer) == 2.0u"hartree"
end

@testset "Smoothed nuclear mathematics" begin
    h = m4_system(m4_atom(:H))
    he = m4_system(m4_atom(:He))
    @test_throws ArgumentError Harrison(c=.1,accuracy=.1)
    @test_throws ArgumentError Harrison()
    @test_throws ArgumentError GaussianNucleus(c=-1)
    @test_throws ArgumentError Gygi(a=0)
    @test_throws ArgumentError Gygi(a=1e6)
    @test_throws ArgumentError Gygi(a=1.,rtol=1e-20)
    @test_throws ArgumentError NuclearPotential(h,Gygi(a=1.,maxiter=1))
    v = NuclearPotential(he,Harrison(accuracy=1e-4))
    c = (1e-4/(0.00435*2^5))^(1/3)
    @test v.nuclei[1].radial.c ≈ c
    @test v(0.,0.,0.) ≈ -2/c * 23/(3sqrt(π))
    @test v(1e-10,0.,0.) ≈ v(0.,0.,0.)
    @test v(100.,0.,0.) ≈ -.02
    for n in 0:2
        moment,err = quadgk(x -> -x^(1+n)*erfc(x) +
                            x^(2+n)*(exp(-x^2)+16exp(-4x^2))/(3sqrt(π)),0.,1.,Inf;atol=2e-14)
        @test abs(moment) < 3e-14
    end

    for (a,reference) in zip((1.,2.,4.,6.,8.),
                             (-.3644229386003,-.1965341894148,-.1020055863243,-.0688425627335,-.0519470284096))
        g = NuclearPotential(h,Gygi(;a))
        b = only(g.nuclei).radial.b
        @test b < 0
        @test b ≈ reference atol=6e-13
        @test g(0.,0.,0.) ≈ -.5-3a^2*b-6a/sqrt(π)
        @test g(1e150,0.,0.) ≈ -1e-150 rtol=2e-15
        analytic(r) = exp(-r*erf(a*r)+b*exp(-(a*r)^2))/sqrt(π)
        @test first(quadgk(r -> 4π*r^2*analytic(r)^2,0.,.2,2.,Inf;rtol=1e-13)) ≈ 1 atol=5e-14
        for r in (.005,.16,1.3,20.)
            ϕ, dϕ = analytic(r),ForwardDiff.derivative(analytic,r)
            d²ϕ = ForwardDiff.derivative(t -> ForwardDiff.derivative(analytic,t),r)
            @test gygi_orbital(only(g.nuclei),r,0.,0.) ≈ ϕ
            @test ϕ > 0
            @test g(r,0.,0.) ≈ (d²ϕ/2+dϕ/r)/ϕ-.5 atol=4e-12
        end
        @test NuclearPotential(he,Gygi(;a))(.24,0.,0.) ≈ 4g(.48,0.,0.)
    end
    for model in (Harrison(c=.4),GaussianNucleus(c=.3),Gygi(a=2.))
        f = NuclearPotential(h,model)
        @test ForwardDiff.gradient(f,zeros(3)) == zeros(3)
        @test all(isfinite,ForwardDiff.hessian(f,zeros(3)))
        @test all(isfinite,ForwardDiff.gradient(f,[.2,.3,.4]))
    end
    h32 = m4_system(m4_atom(:H,(0f0,0f0,0f0)))
    g32 = NuclearPotential(h32,Gygi(a=4f0))
    @test @inferred(g32(.1f0,0f0,0f0)) isa Float32
    @test g32(.1f0,0f0,0f0) ≈ NuclearPotential(h,Gygi(a=4.))(.1,0.,0.) rtol=5e-6
    bh = M4Geometry((1,),((big"0.0"*u"bohr",big"0.0"*u"bohr",big"0.0"*u"bohr"),),(false,false,false))
    g = NuclearPotential(bh,Gygi(a=big"2.0"))
    @test g(big"0.1",big"0.0",big"0.0") isa BigFloat
    @test only(g.nuclei).radial.b ≈ -.1965341894148 atol=6e-13
    @test NuclearPotential(bh,Harrison(c=big"0.4"))(big"0.0",big"0.0",big"0.0") ≈
        -23/(3sqrt(big(π))*big"0.4") rtol=big"1e-70"

    center = (.3,-.1,.2)
    s = GaussianSource(center,-.7;alpha=4.)
    p = GaussianSource(center,.7;c=.5u"bohr")
    neutral = GaussianSource(center,0;c=.5)
    @test s(center...) ≈ 1.4/(.5sqrt(π))
    @test s(100.3,-.1,.2) ≈ .007
    @test local_fields(s,p,neutral)(0.,0.,0.) ≈ 0 atol=1e-15
    @test first(quadgk(r -> 4π*r^2*gaussian_charge_density(s,center[1]+r,center[2:3]...),
                       0.,Inf;rtol=1e-12)) ≈ -.7
    @test GaussianSource((0.,0.,0.),2;c=.3)(.2,.3,.4) ==
          NuclearPotential(he,GaussianNucleus(c=.3))(.2,.3,.4)
    @test ForwardDiff.gradient(s,collect(center)) == zeros(3)
end

@testset "Callable Galerkin multiplication and Gaussian seeds" begin
    h = m4_system(m4_atom(:H))
    v = NuclearPotential(h,GaussianNucleus(c=.4))
    source = GaussianSource((.31,0.,0.),-.3;c=.44)
    x,w = gausslegendre(56)
    reference = sum(w[i]*w[j]*w[k]*v(x[i],x[j],x[k]) for i in eachindex(x), j in eachindex(x), k in eachindex(x))/8
    for metric in (:exact,:lumped), u in (u"bohr",u"Å")
        box = uconvert(u,2.0u"bohr")
        grid = ElementGridSymmetricBox(box,2,4;mass_matrix=metric)
        ψ = normalize!(QuantumState(grid,map(_ -> 1.,grid)))
        χ = QuantumState(grid,map(r -> 1+.17im*r[2],grid))
        V = LocalPotential(v;quadrature=16)
        @test all(isfinite,(V*ψ).psi)
        @test braket(ψ,V,χ) ≈ conj(braket(χ,V,ψ))
        @test (adjoint(V)*ψ).psi ≈ (V*ψ).psi
        @test (QuantumSystem.rhf_external(HamiltonOperator(V))*ψ).psi ≈ (V*ψ).psi
        vs = LocalPotential(local_fields(v,source);quadrature=16)
        @test (vs*χ).psi ≈ ((V*χ)+(LocalPotential(source;quadrature=16)*χ)).psi
        vs_ev = LocalPotential(local_fields(v,source);quadrature=16,unit=u"eV")
        @test uconvert(u"hartree",vs_ev*χ).psi ≈ (vs*χ).psi
        represented = LocalPotential(ScalarOperator(grid,map(r -> v((r .* u)...),grid);unit=u"hartree"))
        xval = ustrip(u"hartree",braket(ψ,V,ψ))
        discrete = ustrip(u"hartree",braket(ψ,represented,ψ))
        if metric === :exact
            @test xval ≈ reference atol=2e-10
            @test abs(xval-discrete) > 1e-5
        else
            @test xval ≈ discrete atol=1e-13
        end
        s = CartesianGaussian((0.,0.,0.),2.)
        block = (s,CartesianGaussian((0.,0.,0.),.6),
                 (CartesianGaussian((0.,0.,0.),1.;angular=ntuple(j -> Int(i==j),3)) for i in 1:3)...)
        seeds = gaussian_orbitals(grid,block)
        @test [braket(a,b) for a in seeds,b in seeds] ≈ Matrix{Float64}(I,5,5)
        @test [a.psi for a in seeds] == [a.psi for a in gaussian_orbitals(grid,block)]
        @test_throws ArgumentError gaussian_orbitals(grid,(s,s))
    end
    legacy = HKQM.ElementGridSymmetricBox(uconvert(u"Å",2.0u"bohr"),2,4)
    migrated = HKQM.nuclear_potential_harrison_approximation(legacy,zeros(3)u"bohr","H";c=.4)
    @test migrated.vals[1] ≈ NuclearPotential(h,Harrison(c=.4))(legacy[1,1,1,1,1,1]...)
end

function m4_grid(bounds,n;T=Float64,mass_matrix=:exact)
    axis = ElementGridVectorLobatto(T,ElementVector((collect(bounds) .* u"bohr")...),n)
    return ElementGridArray(axis,axis,axis;mass_matrix)
end

@testset "Isolated electronic solver integration" begin
    common = (; maxiter=160,verbosity=0,damping=.7,energy_tol=nothing,overlap_tol=nothing,residual_tol=2e-5)
    g = Gygi(a=1.)
    for (name,Z,Q,bounds,shift) in ((:H,1,0,(-8.,-3.,-1.,0.,1.,3.,8.),-.7),
                                     (:He,2,1,(-6.,-2.,-.5,0.,.5,2.,6.),-2.))
        system = m4_system(m4_atom(name))
        grid = m4_grid(bounds,5)
        out = IOBuffer()
        r = electronic_structure(system;grid,nuclear_potential=g,charge=Q,shift,io=out,common...)
        @test r.solver.converged
        @test isempty(take!(out))
        @test r.solver isa EigensolveResult && r.configuration.electron_count == 1
        @test r.electronic_energy == r.total_energy
        @test ustrip(u"hartree",r.electronic_energy) ≈ -Z^2/2 atol=5e-4
        ψ = only(r.solver.states)
        ϕ = QuantumState(grid,map(x -> gygi_orbital(only(r.nuclear_potential.nuclei),x...),grid))
        @test norm(ϕ) ≈ 1 atol=2e-3
        @test abs(braket(ψ,normalize!(ϕ))) > .9999
    end

    grid = m4_grid((-6.,-2.,-.5,0.,.5,2.,6.),5)
    he = m4_system(m4_atom(:He))
    result = rhf(he;grid,nuclear_potential=g,shift=-1,common...)
    @test result.solver.converged && result.solver.diagnostics.electrons ≈ 2
    @test result.solver.energy.total == result.electronic_energy == result.total_energy
    @test -2.9u"hartree" < result.total_energy < -2.8u"hartree"

    h2 = m4_system(m4_atom(:H,(0.,0.,-.7)),m4_atom(:H,(0.,0.,.7)))
    grid = m4_grid((-7.,-3.,-1.,0.,1.,3.,7.),5)
    result = rhf(h2;grid,nuclear_potential=Harrison(c=.4),shift=-.8,common...)
    @test result.solver.converged
    @test -1.16u"hartree" < result.total_energy < -1.1u"hartree"
    @test result.total_energy ≈ result.electronic_energy + (1/1.4)u"hartree"
    gaussian = electronic_structure(h2;grid,nuclear_potential=GaussianNucleus(c=.4),shift=-1.,
                                    charge=1,sources=(GaussianSource((.16,0.,0.),-.1;c=.4),),common...)
    @test gaussian.solver.converged && gaussian.configuration.electron_count == 1
    @test gaussian.electronic_energy == only(gaussian.solver.energies)
    @test gaussian.total_energy ≈ gaussian.electronic_energy + (1/1.4)u"hartree"

    grid32 = m4_grid((-8f0,-3f0,-1f0,0f0,1f0,3f0,8f0),5;T=Float32)
    h32 = m4_system(m4_atom(:H,(0f0,0f0,0f0)))
    h = electronic_structure(h32;grid=grid32,nuclear_potential=Gygi(a=1f0),shift=-.7f0,
                             merge(common,(;residual_tol=1f-3))...)
    @test h.solver.converged && eltype(only(h.solver.states).psi) === Float32
    @test ustrip(u"hartree",h.total_energy) ≈ -.5 atol=6e-4
end

include(joinpath(@__DIR__,"..","benchmark","milestone4.jl"))

@testset "Milestone 4 measurement record" begin
    job = m4_case("fixture","H",:gygi,2.,[-4.,0.,4.];n=3,q=5,maxiter=0)
    seen = []
    mktempdir() do directory
        file = joinpath(directory,"runs.toml")
        # The fixture fallback also works in a Pkg.test() checkout without Git.
        record = milestone4_case(job;environment=Dict("fixture"=>true))
        @test record["status"] == "maxiter"
        @test record["unique_dof"] == 125
        @test record["configuration"]["electron_count"] == 1
        @test length(record["resolved_nuclei"]) == 1
        @test !haskey(record,"diagnostics_error")
        open(file,"w") do io
            TOML.print(io,Dict("run"=>[record]))
        end
        reread = only(TOML.parsefile(file)["run"])
        @test reread["E_total"] == record["E_total"]
        milestone4_study([job];output=file,environment=Dict("fixture"=>true),
                         on_result=r -> push!(seen,r["id"]))
        @test isempty(seen) && length(TOML.parsefile(file)["run"]) == 1
    end
end
