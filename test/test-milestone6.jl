include("milestone6-fixtures.jl")

@testset "Milestone 6 workspaces and batching on CPU" begin
    m6_transform(Array)
    grid = m6_grid()
    ψ = M6H.sample_grid(r -> complex(exp(-sum(abs2,r)/3),0.03*r[1]),grid)
    ws = GreenWorkspace(grid,ψ)
    for k in (.2,.7)
        @test apply_helmholtz(grid,ψ,k;workspace=ws) ≈ apply_helmholtz(grid,ψ,k)
    end
    @test_throws ArgumentError apply_poisson!(ψ,grid,ψ;workspace=ws)
    @test_throws ArgumentError M6Q.estimate_execution_bytes(grid;budget=1)
    @test M6Q.estimate_execution_bytes(grid;xc=true,xc_batch_size=3).xc >
          M6Q.estimate_execution_bytes(grid;xc=true).xc
    state = QuantumState(grid,ψ)
    pbe = XCFunctional(:pbe)
    @test xc_energy(pbe,state;batch_size=3) ≈ xc_energy(pbe,state)
    @test (xc_operator(pbe,state;batch_size=3)*state).psi ≈ (xc_operator(pbe,state)*state).psi
    @test_throws ArgumentError xc_operator(pbe,state;batch_size=0)
end

@testset "Milestone 6 fixed-state HF derivatives" begin
    grid = m6_grid(;metric=:lumped)
    coefficients = M6H.sample_grid(r -> complex(exp(-sum(abs2,r)/3),0.03*r[1]),grid)
    h = HamiltonOperator(LocalPotential((x,y,z)->-exp(-x*x-y*y-z*z)))
    function energy(t)
        x = coefficients .* (1+t[1]+im*t[2]) .+ t[1].*abs2.(coefficients)
        sd = SlaterDeterminant(QuantumState(grid,x))
        return ustrip(u"hartree",hf_energy_components(h,sd).total)
    end
    point = [.02,.1]
    gradient = M6Q.ForwardDiff.gradient(energy,point)
    for i in eachindex(point)
        e = [i == j ? 1e-5 : 0. for j in eachindex(point)]
        @test gradient[i] ≈ (energy(point+e)-energy(point-e))/2e-5 atol=2e-8
    end
end
