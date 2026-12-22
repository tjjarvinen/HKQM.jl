using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using LinearAlgebra, Unitful, UnitfulAtomic

include("rhf-reference.jl")

rhf_sample(grid,f) = QuantumState(grid,map(r -> f(r...),grid))
rhf_au(x) = ustrip(u"hartree",x)

@testset "RHF projected products and independent fixed-grid reference" begin
    axis = ElementGridVectorLobatto(ElementVector(-4u"bohr",0u"bohr",4u"bohr"),3)
    potential(x,y,z) = -5exp(-(.25x*x+.7y*y+.9z*z))
    h = HamiltonOperator(LocalPotential(potential;quadrature=5))
    for mass_matrix in (:exact,:lumped)
        grid = ElementGridArray(axis,axis,axis;mass_matrix,tail_correction=true)
        ψ = rhf_sample(grid,(x,y,z) -> (1+0.15im*y)*exp(-(x*x+y*y+z*z)/4))
        χ = rhf_sample(grid,(x,y,z) -> (x+0.2im*z)*exp(-(x*x+y*y+z*z)/5))
        ϕ = rhf_sample(grid,(x,y,z) -> (1+x*y+0.3im*x)*exp(-(x*x+y*y+z*z)/6))
        sd = SlaterDeterminant(ψ,χ)
        @test_throws ArgumentError SlaterDeterminant(ψ,ψ)
        @test_throws ArgumentError SlaterDeterminant([ψ,ψ];orthogonalize=false)
        @test_throws ArgumentError SlaterDeterminant(QuantumState[])
        ref = rhf_reference(grid,potential)
        U = hcat([vec(s.psi) for s in sd]...)
        q = projected_product(sd[1],sd[2];conjugate_left=true)
        @test vec(q.psi) ≈ ref.product(conj(U[:,1]),U[:,2]) atol=2e-15
        if mass_matrix === :lumped
            @test q.psi == ketbra(sd[1],sd[2])
        end
        F = fock_operator(h,sd)
        K = exchange_operator(sd)
        Fref,Eref = reference_fock(ref,U)
        @test vec((F*ϕ).psi) ≈ Fref*vec(ϕ.psi) atol=3e-13
        @test (F*(ϕ+2im*χ)).psi ≈ ((F*ϕ)+2im*(F*χ)).psi
        @test braket(χ,K,ϕ) ≈ conj(braket(ϕ,K,χ))
        @test real(braket(ϕ,K,ϕ)) > 0u"hartree"
        @test rhf_au.(fock_matrix(sd,h)) ≈ U'*ref.mass*Fref*U
        energy = hf_energy_components(h,sd)
        @test rhf_au(energy.total) ≈ Eref atol=3e-13
        @test energy.hartree > 0u"hartree" > energy.exchange
        @test hf_energy(sd,h,fock_matrix(sd,h)) ≈ energy.total
        accuracy = rhf_accuracy(h,sd,χ,ϕ)
        @test rhf_au(accuracy.hermiticity) < 1e-12
        @test rhf_au(accuracy.trace_error) < 1e-12
        @test rhf_au(accuracy.action_error) < 1e-12
        @test accuracy.electrons ≈ 4
        @test accuracy.applications.hartree == 1
        @test accuracy.applications.occupied_exchange == 3
        @test accuracy.applications.trial_exchange == 8

        single = SlaterDeterminant(sd[1])
        @test (coulomb_operator(single)*sd[1]).psi ≈ (exchange_operator(single)*sd[1]).psi
        one_energy = hf_energy_components(h,single)
        @test one_energy.hartree ≈ -2one_energy.exchange
        rotated = SlaterDeterminant((sd[1]+im*sd[2])/sqrt(2),(im*sd[1]+sd[2])/sqrt(2))
        @test density_operator(rotated).vals ≈ density_operator(sd).vals
        @test (fock_operator(h,rotated)*ϕ).psi ≈ (F*ϕ).psi
        @test hf_energy(rotated,h) ≈ energy.total

        tangent = ϕ - braket(sd[1],ϕ)*sd[1] - braket(sd[2],ϕ)*sd[2]
        E(t) = rhf_au(hf_energy(SlaterDeterminant(sd[1]+t*tangent,sd[2]),h))
        @test (E(2e-6)-E(-2e-6))/4e-6 ≈ 4real(rhf_au(braket(tangent,F,sd[1]))) atol=2e-8

        # A separate conventional dense SCF uses the same fixed discrete model.
        dense = reference_scf(ref,real.(U[:,1:1]))
        start = SlaterDeterminant(rhf_sample(grid,(x,y,z)->exp(-(x*x+y*y+z*z)/4)))
        common = (; shift=-2,damping=.7,verbosity=0,maxiter=750,residual_tol=2e-6,
                   inner_options=(;maxiter=3000,residual_tol=5e-7))
        for strategy in (:orbital_residual,:nested_scf)
            result = rhf(h,start;strategy,common...)
            @test result.converged
            @test rhf_au(result.energy.total) ≈ dense.energy atol=2e-10
            @test abs(dot(dense.occupied[:,1],ref.mass*vec(result.occupied[1].psi))) ≈ 1
            current_F = fock_operator(h,result.occupied)
            residual = norm(current_F*result.occupied[1]-result.energies[1]*result.occupied[1])
            @test rhf_au(residual) ≈ rhf_au(result.diagnostics.residual) atol=2e-13
        end
        paused = rhf(h,start;maxiter=0,verbosity=0)
        @test paused.status === :maxiter
        @test paused.history[1].energy_change === nothing
        @test rhf(h,start;strategy=:nested_scf,inner_options=(;maxiter=0),verbosity=0).status === :inner_failure
        @test start[1].psi ≈ normalize(rhf_sample(grid,(x,y,z)->exp(-(x*x+y*y+z*z)/4))).psi
        @test_throws ArgumentError rhf(h,3;grid)
    end
end

@testset "RHF initialization, restart, precision and physical units" begin
    grid = ElementGridSymmetricBox(12.0u"bohr",2,6;mass_matrix=:exact)
    potential(x,y,z) = -6exp(-(.25x*x+.7y*y+.9z*z))
    h = HamiltonOperator(LocalPotential(potential))
    common = (;shift=-4,damping=.7,verbosity=0)
    noninteracting = rhf(h,2;grid,interaction_scale=0,common...)
    @test noninteracting.converged
    @test noninteracting.diagnostics.initialization.status === :converged
    @test noninteracting.energies ≈ noninteracting.diagnostics.initialization.energies
    @test noninteracting.energy.total ≈ 2sum(noninteracting.energies)
    @test noninteracting.diagnostics.applications.hartree == 0
    @test noninteracting.energy.hartree == noninteracting.energy.exchange == 0u"hartree"

    sd = noninteracting.occupied
    complex_trial = QuantumState(grid,sd[1].psi .* map(r -> 1+.08im*r[2],grid))
    solved = rhf(h,complex_trial;common...,residual_tol=2e-6)
    @test solved.converged
    @test eltype(solved.occupied[1].psi) === ComplexF64
    @test solved.diagnostics.electrons ≈ 2
    @test rhf(h,solved.occupied;common...,energy_tol=nothing,overlap_tol=nothing,
              residual_tol=2e-6,maxiter=0).converged
    high = rhf_sample(grid,(x,y,z)->(1+.1cos(6x))*exp(-(x*x+y*y+z*z)/.22))
    initial = rhf(h,high;common...,maxiter=0)
    @test initial.energies[1] > 0u"hartree"
    advanced = rhf(h,high;common...,maxiter=1)
    @test advanced.iterations == 1
    @test advanced.diagnostics.applications.helmholtz == 1

    buffer = IOBuffer()
    rhf(h,sd;io=buffer,common...,strategy=:nested_scf,maxiter=1)
    @test isempty(take!(buffer))
    rhf(h,sd;io=buffer,verbosity=1,shift=-4,damping=.7,maxiter=0)
    @test occursin("RHF sweep 0",String(take!(buffer)))

    ga = ElementGridSymmetricBox(uconvert(u"Å",12.0u"bohr"),2,6;mass_matrix=:exact)
    scale = ustrip(u"bohr",1u"Å")
    ha = HamiltonOperator(LocalPotential((x,y,z)->potential(scale*x,scale*y,scale*z)))
    indicated = SlaterDeterminant(QuantumState(ga,sd[1].psi))
    @test hf_energy(indicated,ha) ≈ hf_energy(sd,h)
    @test_throws ArgumentError fock_operator(h,sd)*indicated[1]

    single = ElementGridSymmetricBox(Float32,12f0*u"bohr",2,6;mass_matrix=:exact)
    numerical = ScalarOperator(single,map(r -> Float32(potential(r...)),single);unit=u"hartree")
    single_h = HamiltonOperator(numerical)
    single_trial = QuantumState(single,ComplexF32.(sd[1].psi))
    single_result = rhf(single_h,single_trial;common...,residual_tol=8f-5,
                        overlap_tol=8f-5,energy_tol=3f-5)
    @test single_result.converged
    @test eltype(single_result.occupied[1].psi) === ComplexF32
    @test single_result.diagnostics.electrons ≈ 2 atol=2f-5
end
