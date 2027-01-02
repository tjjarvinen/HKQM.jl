using Test
using LinearAlgebra
import HKQM
using HKQM: @u_str, UnitfulAtomic, ustrip, uconvert, unit
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
include("../development/examples/magnetic-models.jl")
include("../development/examples/current-export.jl")

const M7H = HKQM.HelmholtzKernel
const M7Q = HKQM.QuantumSystem
const M7_OPTIONS = (; shift=-4.,damping=.7,verbosity=0,maxiter=500,
                    overlap_tol=nothing,energy_tol=nothing,residual_tol=2e-8)

function m7_current_error(a,b)
    return sqrt(sum(real(M7H.metric_dot(a.grid,x-y,x-y)) for (x,y) in zip(a.components,b.components)))
end

@testset "Milestone 7 weak magnetic action and independent fields" begin
    for (metric,T) in ((:exact,Float64),(:lumped,Float64),(:lumped,Float32))
        grid = magnetic_model_grid(;radius=2,order=4,metric,T,fractions=(-1,-.28,1))
        x = M7H.sample_grid(r -> complex(one(T)+r[1]/4,r[2]/3),grid)
        y = M7H.sample_grid(r -> complex(r[2]*r[3],one(T)+r[3]/3),grid)
        s,t = QuantumState(grid,x),QuantumState(grid,y)
        h = HamiltonOperator(LocalPotential((x,y,z)->zero(T)))
        # A_x ∝ x has nonzero divergence. The boundary contribution to the
        # integration-by-parts identity is explicit when the test has a trace.
        A(x,y,z) = (x/7,y/13,z/17)
        m = MagneticHamiltonian(h,grid,A)
        tol = T === Float32 ? 3f-5 : 2e-12
        @test braket(s,m*t) ≈ conj(braket(t,m*s)) rtol=tol
        @test eltype((m*s).psi) === Complex{T}
        sampled = ntuple(d -> M7H.sample_grid(r -> A(r...)[d],grid),3)
        mgrid = MagneticHamiltonian(h,grid,sampled)
        @test (mgrid*s).psi ≈ (m*s).psi rtol=tol
        operators = map(v -> ScalarField(grid,v),sampled)
        @test (MagneticHamiltonian(h,grid,operators)*s).psi ≈ (m*s).psi rtol=tol
        mzero = MagneticHamiltonian(h,grid,uniform_vector_potential((0,0,0)))
        @test (mzero*s).psi ≈ (h*s).psi atol=tol
        @test_throws ArgumentError MagneticHamiltonian(h,grid,(x,y,z)->(1im,0,0))
        @test_throws DimensionMismatch MagneticHamiltonian(h,grid,(ones(T,2,2,2),sampled[2],sampled[3]))

        p = M7H.sample_grid(r -> (4-r[1]^2)*(4-r[2]^2)*(4-r[3]^2),grid)
        q = M7H.sample_grid(r -> one(T)+r[1]/3,grid)
        P,S = QuantumState(grid,p),QuantumState(grid,q)
        if metric === :exact
            # Expanded strong form against a vanishing-trace test. A² times
            # the linear trial polynomial fits the represented basis.
            strong = M7H.sample_grid(grid) do r
                ax,ay,az = A(r...)
                ϕ = 1+r[1]/3
                -im*(ax/3+(1/7+1/13+1/17)*ϕ/2) + (ax^2+ay^2+az^2)*ϕ/2
            end
            delta = m*S - h*S
            @test braket(P,delta) ≈ braket(P,QuantumState(grid,strong,u"hartree")) rtol=2e-12
            fixed(t) = MagneticHamiltonian(h,grid,(x,y,z)->(0,t*x,0))
            energy(t) = real(ustrip(u"hartree",braket(tstate,fixed(t)*tstate)))
            tstate = QuantumState(grid,M7H.sample_grid(r -> complex(r[1],r[2]),grid))
            derivative = M7Q.ForwardDiff.derivative(energy,0.)
            @test abs(derivative) > .01
            @test derivative ≈ (energy(1e-4)-energy(-1e-4))/2e-4 rtol=1e-8
        end

        # A manufactured field provides exact orientation, divergence and flux.
        j = CurrentField(grid,(fill(T(2),size(grid)),sampled[2],sampled[3]))
        @test current_divergence(j) ≈ fill(T(1/13+1/17),size(grid)) atol=tol
        flux = current_flux(j,1,2;sign=-1)
        @test ustrip(flux/(j.scale*(1u"bohr")^2)) ≈ -32 rtol=tol
        signed = azimuthal_current(j,(0,0,1))
        @test signed[1,end,1] < zero(signed[1,end,1])
        @test unit(signed) == unit(j)
    end

    grid = magnetic_model_grid(;radius=2,order=3,fractions=(-1,-.3,1))
    v = ntuple(d -> M7H.sample_grid(r -> d+sum(r),grid),3)
    j = CurrentField(grid,v)
    mktempdir() do directory
        file=export_current_vtr(joinpath(directory,"test.vtr"),grid;
                                fields=(; current=j,magnitude=current_magnitude(j)),
                                metadata=(; direction=(0,0,1)))
        @test isfile(file)
        info = HKQM.TOML.parsefile(file*".toml")
        @test info["shape"] == collect(size(grid))
        @test info["vector_order"] == ["x","y","z"]
        @test info["metadata"]["direction"] == [0,0,1]
    end
end

@testset "Milestone 7 harmonic and gauge response" begin
    grid = magnetic_model_grid(;order=10,radius=5)
    opts = merge(M7_OPTIONS,(;shift=-8.,damping=.45))
    B = .1
    z = (0.,0.,1.)
    h,seed = harmonic_model(grid)
    e0 = eigensolve(h,seed;opts...)
    mh = MagneticHamiltonian(h,grid,uniform_vector_potential(B .* z))
    eB = eigensolve(mh,e0.states;opts...)
    @test e0.converged && eB.converged
    @test ustrip(u"hartree",only(eB.energies)) ≈ sqrt(1+B^2/4)+.5-5 atol=2e-4
    field_in_tesla = uconvert(u"T",B*ATOMIC_MAGNETIC_FIELD)
    m_unitful = MagneticHamiltonian(h,grid,uniform_vector_potential((0u"T",0u"T",field_in_tesla)))
    @test (m_unitful*only(eB.states)).psi ≈ (mh*only(eB.states)).psi
    dia = current_density(mh,eB;component=:diamagnetic)
    para = current_density(mh,eB;component=:paramagnetic)
    jj = current_density(mh,eB)
    @test m7_current_error(jj,combine_currents((dia,para),(1,1))) < 5e-14
    r = uniform_magnetic_response(h,e0;direction=z,iterations=45,shift=opts.shift,damping=opts.damping)
    ξ = magnetizability(r)[3]/(ATOMIC_CURRENT*(1u"bohr")^4/ATOMIC_MAGNETIC_FIELD)
    @test ustrip(ξ) ≈ -.25 atol=3e-4
    @test last(r.history).tangent_orthogonality < 1e-12
    tangent = only(response_states(r;part=:tangent)).psi
    primal = only(response_states(r;part=:primal)).psi
    @test maximum(abs,tangent) < 3e-4
    @test maximum(abs,2 .* real.(conj.(primal).*tangent)) < 1e-13
    jdia = current_response(r;component=:diamagnetic)
    analytic_jx = M7H.sample_grid(v -> v[2]/2 * exp(-sum(abs2,v))/π^(3/2),grid)
    @test maximum(abs,jdia.components[1]-analytic_jx) < 4e-4
    @test response_energy(r).tangent.total ≈ 0 atol=1e-13

    h,seed = harmonic_model(grid,(.85,1.22,1.))
    ref = eigensolve(h,seed;opts...)
    @test ref.converged
    fields = (uniform_vector_potential(B.*z),
              uniform_vector_potential(B.*z;origin=(.4,-.17,.1)),
              (x,y,z)->(0.,B*x,0.),
              (x,y,z)->(-B*y/2+.12x,B*x/2,0.))
    runs = map(fields) do A
        hB = MagneticHamiltonian(h,grid,A)
        sB = eigensolve(hB,ref.states;opts...)
        @test sB.converged
        @test ustrip(u"hartree",only(sB.energies)) ≈
              sqrt((.85+1.22)^2+B^2)/2+.5-5 atol=4e-4
        return sB,current_density(hB,sB)
    end
    for (_,j) in runs[2:end]
        @test m7_current_error(j,runs[1][2]) < 8e-4
    end
    pure = MagneticHamiltonian(h,grid,(x,y,z)->(.12x,0.,0.))
    er = eigensolve(pure,ref.states;opts...)
    @test er.converged
    @test abs(only(er.energies)-only(ref.energies)) < 2e-5u"hartree"
    @test maximum(abs,current_magnitude(current_density(pure,er))) < 5e-4
    phase = M7H.sample_grid(r -> cis(-.06r[1]^2),grid)
    expected = QuantumState(grid,phase .* only(ref.states).psi)
    @test abs(braket(expected,only(er.states))) ≈ 1 atol=2e-5

    cols = collect(cartesian_magnetic_response(h,ref;iterations=20,shift=opts.shift,damping=opts.damping))
    d = (.25,-.2,1.1)
    direct = uniform_magnetic_response(h,ref;direction=d,iterations=20,shift=opts.shift,damping=opts.damping)
    @test m7_current_error(current_response(direct),combine_currents(map(current_response,cols),d)) < 5e-12
end

@testset "Milestone 7 restricted magnetic SCF and differentiation" begin
    grid = magnetic_model_grid(;order=5,radius=4)
    h = gaussian_well(grid)
    init = gaussian_orbitals(grid,(CartesianGaussian((0,0,0),1),))
    B = .12
    # General, nonuniform field with nonzero divergence, at nonzero reference.
    A(x,y,z,t) = (-t*y/2+t*.02x*x,t*x/2+t*.03z*z,zero(t))
    model(t) = MagneticHamiltonian(h,grid,(x,y,z)->A(x,y,z,t))
    opts = merge(M7_OPTIONS,(;shift=-5.,residual_tol=1e-8))
    eig = eigensolve(h,init;opts...)
    @test eig.converged
    for id in (nothing,:lda,:pbe,:pbe0)
        f = isnothing(id) ? nothing : XCFunctional(id)
        solve(H,s) = isnothing(f) ? rhf(H,s;opts...) : dft(H,s;functional=f,opts...)
        ref = solve(h,eig.states)
        m = model(B)
        plus,minus = solve(m,ref.occupied),solve(model(-B),ref.occupied)
        @test ref.converged && plus.converged && minus.converged
        @test plus.energy.total ≈ minus.energy.total atol=5e-11u"hartree"
        @test abs(imag(braket(only(plus.occupied),m*only(plus.occupied)))) < 1e-13u"hartree"
        @test braket(only(plus.occupied),only(plus.occupied)) ≈ 1 atol=2e-13
        @test :magnetic in keys(plus.energy)
        if isnothing(f)
            nested = rhf(m,ref.occupied;opts...,strategy=:nested_scf,
                         inner_options=(;residual_tol=2e-9,maxiter=500))
            @test nested.converged
            @test nested.energy.total ≈ plus.energy.total atol=5e-10u"hartree"
        end
        j = current_density(m,plus)
        @test m7_current_error(j,current_density(m,plus;orbital=1)) < 2e-14
        @test m7_current_error(j,current_density(m,[im*only(plus.occupied)])) < 2e-14

        r = magnetic_response(h,plus,A,B;iterations=55,shift=-5,damping=.7,functional=f)
        @test last(r.history).tangent_orthogonality < 1e-12
        @test last(r.history).tangent_residual < 1e-3*first(r.history).tangent_residual
        actual = current_response(r)
        @test m7_current_error(actual,combine_currents((current_response(r;component=:paramagnetic),
                                                      current_response(r;component=:diamagnetic)),(1,1))) < 2e-13
        for ε in (.01,.003)
            lo,hi = model(B-ε),model(B+ε)
            l,u = solve(lo,plus.occupied),solve(hi,plus.occupied)
            @test l.converged && u.converged
            fd = combine_currents((current_density(hi,u),current_density(lo,l)),(1/(2ε),-1/(2ε)))
            @test m7_current_error(actual,fd) < 3e-5
            @test response_energy(r).tangent.total ≈ ustrip(u"hartree",u.energy.total-l.energy.total)/(2ε) atol=6e-6
        end
        isnothing(f) || close(f)
    end
    @test_throws ArgumentError magnetic_response(h,eig,A,B;iterations=0,shift=-5)

    # A complex occupied rotation leaves the charge current and Fock
    # exchange unchanged. Individual orbital contributions can differ.
    block = SlaterDeterminant(gaussian_orbitals(grid,(
        CartesianGaussian((0,0,0),1),
        CartesianGaussian((0,0,0),1;angular=(1,0,0)))))
    u,v = block
    rotated = SlaterDeterminant((u+im*v)/sqrt(2),(im*u+v)/sqrt(2))
    m = model(B)
    j = current_density(m,block)
    @test m7_current_error(j,current_density(m,rotated)) < 2e-13
    orbitals = (current_density(m,block;orbital=1),current_density(m,block;orbital=2))
    @test m7_current_error(j,combine_currents(orbitals,(1,1))) < 2e-13
    @test hf_energy_components(m,block).exchange ≈ hf_energy_components(m,rotated).exchange
    quality = rhf_accuracy(m,rotated,u,v)
    @test quality.hermiticity < 2e-12u"hartree"
    @test quality.action_error < 2e-12u"hartree"
end
