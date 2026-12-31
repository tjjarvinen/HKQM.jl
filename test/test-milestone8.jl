using Test, LinearAlgebra, AtomsBase, Unitful, UnitfulAtomic, ForwardDiff
import HKQM
using HKQM: kB, MB, GB, TB, KiB, MiB, GiB, TiB
using HKQM.HelmholtzKernel, HKQM.QuantumSystem

const M8H = HKQM.HelmholtzKernel
const M8Q = HKQM.QuantumSystem
m8_rule(::Type{T}=Float64) where T = AuxiliaryGrid(T,(0,.5,2,8,32),(5,5,5,5))

@testset "Milestone 8 grid geometry and conversion" begin
    grid = ElementGridSymmetricBox(Float32,6u"bohr";nelements=(1,2,1),npoints=(3,4,3),
                                  tgrid=m8_rule(Float32),tail_correction=true)
    @test size(grid) == (3,7,3)
    @test element_bounds(grid,1) == (-3u"bohr",3u"bohr")
    @test grid.mass_matrix === :exact
    @test eltype(similar(grid)) == eltype(grid)
    @test eltype(similar(grid,ComplexF64)) === ComplexF64
    @test occursin("degree",sprint(show,MIME"text/plain"(),grid))
    @test occursin("exact",sprint(show,grid))
    @test ElementGridArray(grid;array_type=Array) === grid
    wide = ElementGridArray(Float64,grid;array_type=Array)
    rebuilt = ElementGridSymmetricBox(Float64,6u"bohr";nelements=(1,2,1),npoints=(3,4,3),
                                     tgrid=m8_rule(),tail_correction=true)
    @test wide.Ttensor[2].Tmat == rebuilt.Ttensor[2].Tmat
    @test wide.mass_factors[2].U == rebuilt.mass_factors[2].U
    @test wide.r == rebuilt.r
    @test wide.tail_correction
    state = QuantumState(grid,(x,y,z)->complex(x,y-z);unit=u"eV")
    s = QuantumState(wide,state)
    @test get_values(s) == get_values(state)
    @test eltype(s) === ComplexF64 && unit(s) == u"eV"
    @test get_values(s) !== get_values(state)
    @test size(similar(state,Float64)) == size(grid)
    wrong = ElementGridSymmetricBox(6u"bohr";nelements=(1,2,1),npoints=(3,4,3),
                                   mass_matrix=:lumped,tgrid=m8_rule())
    @test_throws ArgumentError QuantumState(wrong,state)
    coords = [(10,2,-1),(12u"bohr",3u"bohr",-1u"bohr")]
    auto = generate_grid(coords;resolution=:high,padding=2u"bohr",npoints=3,tgrid=m8_rule())
    @test element_bounds(auto,1) == (8u"bohr",14u"bohr")
    @test element_bounds(auto,3) == (-3u"bohr",1u"bohr")
    @test size(auto) == (7,7,5)
    @test auto.mass_matrix === :exact
    @test_throws ArgumentError generate_grid([])
    @test_throws ArgumentError generate_grid(coords;padding=0)
    @test_throws ArgumentError ElementGridSymmetricBox(6u"bohr";nelements=(1,2),npoints=2)
end

@testset "Milestone 8 fields, projections and operator adjoints" begin
    for mass_matrix in (:exact,:lumped)
        grid = ElementGridSymmetricBox(4u"bohr";nelements=1,npoints=3,mass_matrix,
                                       tgrid=m8_rule(),tail_correction=true)
        a = ScalarField(grid,(x,y,z) -> (1+im)*x^2 + z^2;unit=u"hartree")
        b = ScalarField(grid,(x,y,z) -> x+y*z)
        s = normalize(QuantumState(grid,(x,y,z) -> 1+x+im*y))
        t = QuantumState(grid,(x,y,z) -> z-x*y-im*y)
        A,B = ScalarOperator(a),ScalarOperator(b)
        @test get_values(a*b) == get_values(a) .* get_values(b)
        @test (a*b)[1,1,1] == a[1,1,1]*b[1,1,1]
        @test isapprox(get_values((A*B)*s),get_values(ScalarOperator(a*b)*s)) == (mass_matrix === :lumped)
        @test braket(s,(A*B),t) ≈ braket((A*B)'*s,t)
        d = DerivativeOperator(2,1)
        @test braket(s,d,t) ≈ braket(d'*s,t) atol=1e-12u"bohr^-1"
        @test expectation(A,s) ≈ braket(s,A*s)
        @test_throws Unitful.DimensionError a+b
        @test_throws ArgumentError LocalPotential(b)
        @test integrate(electron_density(s)) ≈ 1
        @test integrate(charge_density(s)) ≈ -1u"e_au"
        @test unit(electric_potential(charge_density(s))) == u"hartree"
        f = ScalarField(grid,(x,y,z) -> x+2y-3z;unit=u"hartree")
        g = gradient(f)
        @test get_values(g[2]) ≈ fill(2.0,size(grid))
        @test unit(g[2]) == u"hartree/bohr"
        @test maximum(abs,get_values(curl(g)[1])) < 1e-12
        @test maximum(abs,get_values(divergence(g))) < 1e-12
        ex = VectorField(grid,(fill(grid,1.),fill(grid,0.),fill(grid,0.)))
        ez = VectorField(grid,(fill(grid,0.),fill(grid,0.),fill(grid,1.)))
        @test all(==(-1),get_values(cross(ex,ez)[2]))
        @test all(iszero,get_values(dot(ex,ez)))
        r = position_operator(grid)
        @test get_values(cross(VectorOperator(r[1],0*r[2],0*r[3]),
                               VectorOperator(0*r[1],0*r[2],r[3]))[2]*s) ≈
              -get_values((r[1]*r[3])*s)
        source = get_values(t)
        load,out = similar(source),similar(source)
        ws = GreenWorkspace(grid,source)
        @test occursin("scratch",sprint(show,ws))
        poisson_load!(load,grid,source;workspace=ws)
        @test project_load!(load,grid) ≈ apply_poisson!(out,grid,source;workspace=ws)
        @test out ≈ apply_poisson(grid,source)
        k = .25u"bohr^-1"
        helmholtz_load!(load,grid,source,k;workspace=ws)
        @test project_load!(load,grid) ≈ apply_helmholtz!(out,grid,source,k;workspace=ws)
        @test out ≈ apply_helmholtz(grid,source,k)
        @test get_values(solve_poisson(a)) ≈ get_values(apply_poisson(a))/(4π)
        @test get_values(solve_helmholtz(a,k)) ≈ get_values(apply_helmholtz(a,k))/(4π)
        @test unit(apply_poisson(a)) == u"hartree*bohr^2"
        @test get_values(PoissonOperator()*t) ≈ apply_poisson(grid,source)
        @test get_values(HelmholtzOperator(k)*t) ≈ out
        @test_throws ArgumentError apply_poisson!(source,grid,source)
        @test_throws DimensionMismatch apply_poisson!(zeros(1,1,1),grid,source)
        @test_throws ArgumentError helmholtz_load!(load,grid,source,-1.0)
    end
end

@testset "Milestone 8 solvers, result restart and resource controls" begin
    grid = ElementGridSymmetricBox(8u"bohr";nelements=1,npoints=4,tgrid=m8_rule())
    ψ = QuantumState(grid,(x,y,z)->exp(-(x*x+2y*y+z*z)/4))
    h = HamiltonOperator(LocalPotential((x,y,z)->-7exp(-(x*x+y*y+z*z)/4)))
    common = (;maxiter=0,verbosity=0,energy_tol=nothing,subspace_tol=nothing,residual_tol=nothing)
    eig = eigensolve(h,1;grid,initial_states=ψ,common...)
    @test length(get_states(eig)) == length(orbital_energies(eig)) == 1
    @test integrate(electron_density(eig)) ≈ 1
    original = copy(get_values(ψ))
    hf = rhf(h,2;grid,initial_states=ψ,common...,max_workspace_bytes=1.5MiB)
    @test get_values(ψ) == original
    @test electronic_energy(hf) == total_energy(hf)
    @test get_states(hf) === hf.occupied
    @test integrate(electron_density(hf)) ≈ 2
    @test expectation(h,hf) ≈ 2expectation(h,only(get_states(hf)))
    @test get_values(fock_operator(hf)*ψ) ≈ get_values(fock_operator(h,hf.occupied)*ψ)
    rerun = rhf(h,2;grid,initial_states=hf,common...)
    @test electronic_energy(rerun) ≈ electronic_energy(hf)
    alternate = ElementGridArray(grid.elements...;tgrid=AuxiliaryGrid([.4],[.3]))
    rebound = rhf(h,2;grid=alternate,initial_states=hf,common...)
    @test M8Q.get_elementgrid(rebound) === alternate
    @test M8Q.get_elementgrid(eigensolve(h,1;grid=alternate,initial_states=eig,common...)) === alternate
    ks = dft(h,2;grid,initial_states=rerun,common...,functional=:pbe,xc_batch_size=2)
    @test ks.functional.mode === :cpu
    @test get_values(kohn_sham_operator(ks)*ψ) ≈
          get_values(kohn_sham_operator(h,ks.occupied;functional=:pbe)*ψ)
    @test occursin("XC mode cpu",sprint(show,MIME"text/plain"(),ks))
    @test_throws ArgumentError eigensolve(h,1;grid,initial_states=ψ,common...,overlap_tol=nothing)
    @test_throws ArgumentError rhf(h,4;grid,initial_states=ks,common...)
    @test_throws ArgumentError dft(h,2;grid,initial_states=ks,common...,functional=nothing)
    @test (kB,MB,GB,TB) == (1000,10^6,10^9,10^12)
    @test (KiB,MiB,GiB,TiB) == (1024,2^20,2^30,2^40)
    @test HKQM.workspace_limit(1.5GiB) == 1610612736
    @test HKQM.workspace_limit(10.9) == 10
    @test HKQM.workspace_limit(.5) == 0
    for cap in (0,-1,Inf,NaN,2.0^63,"1 MiB",true)
        @test_throws ArgumentError HKQM.workspace_limit(cap)
    end
    estimate = estimate_memory(grid;method=:dft,electron_count=2,xc_batch_size=2,max_workspace_bytes=1.5MiB)
    @test estimate.bytes.host == estimate.bytes.total
    @test estimate.bytes.device == 0
    @test estimate.bytes.xc_scratch > 0
    @test occursin("green scratch",sprint(show,MIME"text/plain"(),estimate))
    molecule = isolated_system([Atom(:He,[1u"bohr",2u"bohr",3u"bohr"])])
    @test_throws ArgumentError rhf(molecule)
    atom = rhf(molecule;nuclear_potential=GaussianNucleus(c=.4),
               grid_options=(;padding=2,npoints=4,target_width=4,tgrid=m8_rule()),common...)
    @test isconverged(atom) == isconverged(solver_result(atom))
    @test orbital_energies(atom) == orbital_energies(atom.solver)
    @test total_energy(atom) == electronic_energy(atom)
    @test occursin("total charge 2",sprint(show,atom.nuclear_potential))
    hz = MagneticHamiltonian(h,grid;magnetic_field=(0,0,0))
    ref = eigensolve(hz,ψ;common...)
    low = uniform_magnetic_response(h,ref;direction=(0,0,2),iterations=0,reference_tol=100)
    high = uniform_magnetic_response(ref;direction=(0,0,2),iterations=0,reference_tol=100)
    @test high.metadata.direction == (0,0,2)
    @test get_values(only(response_states(high))) ≈ get_values(only(response_states(low)))
    @test current_response(high).metadata.parameter_scale == ATOMIC_MAGNETIC_FIELD
end

@testset "Milestone 8 current selection and coordinate flux" begin
    grid = generate_grid([(0,0,0)];padding=(2,3,4),target_width=(2,3,4),
                         npoints=3,tgrid=m8_rule())
    h = HamiltonOperator(LocalPotential((x,y,z)->-2.0))
    H = MagneticHamiltonian(h,grid;magnetic_field=(0,0,0.01))
    s = normalize(QuantumState(grid,(x,y,z)->complex(x+1,y)))
    t = normalize(QuantumState(grid,(x,y,z)->complex(y+z,x)))
    a = current_density(H,(s,t))
    b = current_density(H,(s,t);orbital=1:2)
    p = current_density(H,(s,t);component=:paramagnetic)
    d = current_density(H,(s,t);component=:diamagnetic)
    @test all(i -> get_values(a)[i] ≈ get_values(b)[i],1:3)
    @test all(i -> a.components[i] ≈ p.components[i]+d.components[i],1:3)
    @test all(i -> a.components[i] ≈ sum(current_density(H,(s,t);orbital=j).components[i] for j in 1:2),1:3)
    @test_throws ArgumentError current_density(H,(s,t);orbital=[1,1])
    @test_throws ArgumentError current_density(H,(s,t);orbital=3)
    negative,positive = split_circulation(a)
    @test get_values(negative+positive) ≈ get_values(azimuthal_current(a))
    j = CurrentField(grid,(fill(grid,0.),M8H.sample_grid(r->r[1],grid),fill(grid,0.)))
    @test abs(ustrip(current_flux(j;axis=:y,position=0u"bohr"))) < 1e-12
    area_scale = j.scale*(1u"bohr")^2
    @test current_flux(j;axis=:y,position=0u"Å",ranges=((0,2),(0,4))) ≈ 8area_scale
    @test current_flux(j;axis=:y,position=0,sign=-1,component=:negative) ≈ -16area_scale
    @test current_flux(j;axis=:y,position=0,sign=-1,component=:positive) ≈ 16area_scale
    @test_throws ArgumentError current_flux(j;axis=:y,position=.1)
    @test_throws ArgumentError current_flux(j;axis=:y,position=0,ranges=((0,1),(0,4)))
    @test_throws ArgumentError azimuthal_current(j)
end

@testset "Milestone 8 large Float32 coefficient reduction" begin
    n = 128^3
    x = ones(Float32,n)
    y = fill(1f-5,n)
    y[1] = 1
    @test M8H.coefficient_dot(x,y) === Float32(sum(Float64,y))
end

@testset "Milestone 8 independent visualization dependency" begin
    @test isnothing(Base.get_extension(HKQM,:HKQMMakieExt))
    @test_throws ArgumentError HKQM.plot_grid(nothing)
    small = ElementGridSymmetricBox(2u"bohr";nelements=1,npoints=3,tgrid=m8_rule())
    state = QuantumState(small,(x,y,z)->complex(x+2y,3z))
    mktempdir() do directory
        file = HKQM.export_vtk(joinpath(directory,"state"),state)
        info = HKQM.TOML.parsefile(file*".toml")
        @test basename(file) == "state.vtr"
        @test info["shape"] == [3,3,3]
        @test info["fields"]["wave_function"]["arrays"] == ["wave_function_real","wave_function_imag"]
        @test_throws DimensionMismatch HKQM.export_vtk(file;fields=(;state,wrong=zeros(3,3,2)))
        @test_throws ArgumentError HKQM.export_vtk(file;fields=(;state,state_real=real.(state.psi)))
    end
end
