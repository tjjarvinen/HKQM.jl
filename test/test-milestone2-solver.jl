@testset "Block bound-state solver" begin
    q = AuxiliaryGrid(Float64,(0.,.125,.5,2.,8.,32.,128.),(10,10,10,8,7,6))
    grid = ElementGridSymmetricBox(12u"bohr",2,6;tgrid=q,mass_matrix=:exact)
    g(r) = exp(-sum(abs2,r)/2)
    trial = QuantumState(grid,map(g,grid))
    odd = QuantumState(grid,map(r->r[1]*g(r),grid))
    V = LocalPotential((x,y,z)->-5exp(-(x*x+y*y+z*z)/3))
    H = HamiltonOperator(V)
    quiet = IOBuffer()
    settings = (; maxiter=90,shift=-2,damping=.45,energy_tol=1e-8,
                overlap_tol=2e-6,residual_tol=2e-5,verbosity=0,io=quiet)
    initial = copy(trial.psi)
    result = eigensolve(H,[trial,odd];settings...)
    @test result.converged
    @test isempty(take!(quiet))
    @test trial.psi == initial
    general = eigensolve(H.T + V,[trial,odd];settings...,maxiter=2)
    @test general.energies ≈ result.history[3].energies
    @test isnothing(general.diagnostics.integral_residuals)
    @test_throws ArgumentError eigensolve(H.T + V,trial;settings...,update=:direct)
    @test issorted(result.energies) && all(e -> e < 0u"hartree",result.energies)
    @test length(result.states) == 2
    @test result.diagnostics.orthogonality < 1e-12
    @test maximum(result.diagnostics.differential_residuals) < 2e-5u"hartree"
    @test length(result.history) == result.iterations+1
    @test result.diagnostics.helmholtz_applications >= 2result.iterations

    # A full block rotation and arbitrary phases leave the fixed-shift common
    # update in the same span. Include a nearly dependent block separately.
    rotated = eigensolve(H,[trial+im*odd,trial-im*odd];settings...,rotation=:each_iteration)
    @test rotated.energies ≈ result.energies rtol=1e-8
    @test minimum(svdvals([braket(a,b) for a in result.states,b in rotated.states])) > 1-1e-9
    near = eigensolve(H,[trial,trial+1e-8odd];settings...,maxiter=0)
    @test near.status === :maxiter
    @test near.diagnostics.orthogonality < 1e-12
    @test_throws ArgumentError eigensolve(H,[trial,trial];settings...)
    @test_throws ArgumentError eigensolve(H,QuantumState[];settings...)
    @test_throws ArgumentError eigensolve(H,trial;settings...,shift=1)
    @test_throws ArgumentError eigensolve(H,trial;settings...,rotation_interval=0)

    direct = eigensolve(H,trial;settings...,maxiter=2,update=:direct,
                        rotation=:periodic,rotation_interval=2,shift_strategy=:adaptive,
                        verbosity=2,io=quiet)
    @test direct.status === :maxiter
    @test !isnothing(direct.diagnostics.integral_residuals)
    @test occursin("Sweep 1",String(take!(quiet)))

    positive = QuantumState(grid,map(r->(-1+2sum(abs2,r))*exp(-sum(abs2,r)),grid))
    normalize!(positive)
    # A high-kinetic-energy component makes the initial Ritz value positive
    # while retaining overlap with the ground state.
    positive.psi .+= 2 .* map(r->cos(4r[1])*g(r),grid)
    normalize!(positive)
    @test real(braket(positive,H,positive)) > 0u"hartree"
    fixed = eigensolve(H,positive;settings...,maxiter=120)
    @test fixed.converged
    @test only(fixed.energies) ≈ first(result.energies) atol=1e-8u"hartree"

    leg = ElementGridVectorLegendre(ElementGridLegendre(-2.,2.,3))
    lg = ElementGridArray(leg,leg,leg;tgrid=q,mass_matrix=:exact)
    lstate = QuantumState(lg,ones(size(lg)))
    @test all(isfinite, apply_poisson(lg,lstate.psi;tail_correction=true))
    @test (V*lstate).psi isa Array{Float64,3}
    @test_throws ArgumentError HamiltonOperatorFreeParticle()*lstate
    @test_throws ArgumentError eigensolve(H,lstate;settings...)
end

@testset "Float32 complex solver and independent convergence controls" begin
    g = ElementGridSymmetricBox(Float32,6f0,1,5;tgrid=AuxiliaryGrid(Float32,(0,.5,2,8,32),6))
    ψ = QuantumState(g,map(r -> (1f0+1f0im)*exp(-sum(abs2,r)),g))
    H = HamiltonOperator(LocalPotential((x,y,z)->-5f0*exp(-(x*x+y*y+z*z))))
    result = eigensolve(H,ψ;verbosity=0,maxiter=0,
                       energy_tol=nothing,overlap_tol=nothing,residual_tol=nothing)
    @test result.converged
    @test only(result.states).psi isa Array{ComplexF32,3}
    @test ustrip(only(result.energies)) isa Float32
    @test norm(helmholtz_equation(only(result.states),H)) ≈ 1f0
    @test result.diagnostics.orthogonality < 3f-6
    positive = eigensolve(HamiltonOperator(LocalPotential((x,y,z)->1f0)),ψ;
                         verbosity=0,maxiter=0,energy_tol=nothing,
                         overlap_tol=nothing,residual_tol=nothing)
    @test positive.status === :unbound_candidates
end
