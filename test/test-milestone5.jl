using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using AtomsBase, ForwardDiff, LinearAlgebra, Unitful, UnitfulAtomic
using FastGaussQuadrature: gausslegendre
import Libxc

m5_energy(e) = ustrip(u"hartree",e)
m5_has_third(f) = all(c -> 3 in c.derivatives,xc_metadata(f).components)
m5_d(f,t,n) = n == 0 ? f(t) : ForwardDiff.derivative(x -> m5_d(f,x,n-1),t)

@testset "Libxc functional metadata and pointwise derivatives" begin
    lda = XCFunctional(:lda_x)
    pbe = XCFunctional(:pbe)
    @test xc_metadata(XCFunctional(:LDA)).components[2].identifier === :lda_c_vwn
    @test xc_metadata(XCFunctional("PBE0")).exact_exchange == .25
    @test xc_metadata(XCFunctional(:b3lyp)).exact_exchange == .20
    @test xc_metadata(XCFunctional(:kt2)).components[1].identifier === :gga_xc_kt2
    @test xc_metadata(XCFunctional(:blyp)).exact_exchange == 0
    @test xc_metadata(XCFunctional(:bp86)).exact_exchange == 0
    for id in (:hyb_gga_xc_hse06,:hyb_gga_xc_camy_b3lyp,:hyb_gga_xc_b2plyp,
               :gga_xc_vv10,:gga_xc_b97_d,:gga_xc_b97_3c,:mgga_x_scan,:gga_k_tfvw,:lda_x_1d,:gga_x_lb,:bad_xc)
        @test_throws ArgumentError XCFunctional(id)
    end
    @test_throws ArgumentError XCFunctional(:gga_c_pbe,:gga_x_pbe)
    @test_throws ArgumentError XCFunctional(:hyb_gga_xc_pbeh,:gga_c_pbe)
    @test_throws ArgumentError evaluate_xc(pbe,.3)
    @test_throws ArgumentError evaluate_xc(pbe,1;sigma=1,derivatives=4)
    @test_throws DomainError evaluate_xc(lda,-big"1e-500")
    @test_throws DomainError evaluate_xc(lda,big"1e500")
    @test_throws DomainError evaluate_xc(lda,NaN)
    @test_throws DomainError evaluate_xc(pbe,.3;sigma=-.1)
    @test_throws DimensionMismatch evaluate_xc(pbe,[.3,.4];sigma=[.1])
    rho = [.11 .28; .7 1.3]
    sigma = [.02 .13; .11 .22]
    orders = 0:(m5_has_third(lda) ? 3 : 2)
    d = evaluate_xc(lda,rho;derivatives=orders)
    A = 3/4*(3/π)^(1/3)
    @test d.zk ≈ -A .* rho.^(1/3)
    @test d.energy_density ≈ -A .* rho.^(4/3)
    @test d.vrho ≈ -(4/3)*A .* rho.^(1/3)
    @test d.v2rho2 ≈ -(4/9)*A .* rho.^(-2/3)
    @test iszero(d.v2rhosigma)
    if m5_has_third(lda)
        @test d.v3rho3 ≈ (8/27)*A .* rho.^(-5/3)
    else
        @test_throws ArgumentError evaluate_xc(lda,rho;derivatives=3)
    end
    for f in (pbe,XCFunctional(:pbe0),XCFunctional(:b3lyp),XCFunctional(:kt2))
        ord = 0:(m5_has_third(f) ? 3 : 2)
        d = evaluate_xc(f,rho;sigma,derivatives=ord)
        expected = map(xc_metadata(f).components) do c
            Libxc.evaluate(Libxc.Functional(c.identifier;n_spin=1);
                           rho=vec(rho),sigma=vec(sigma),derivatives=ord)
        end
        for key in keys(first(expected))
            @test size(d[key]) == size(rho)
            @test vec(d[key]) ≈ sum(e -> vec(e[key]),expected)
        end
        @test all(isfinite,evaluate_xc(f,1e-19;sigma=0))
        @test all(isfinite,evaluate_xc(f,.4;sigma=0))
        @test evaluate_xc(f,0.;sigma=0).energy_density == 0
    end
    for T in (Float32,Float64,BigFloat)
        r,s = T(.37),T(.16)
        d = evaluate_xc(pbe,r;sigma=s,derivatives=0:2)
        @test all(v -> v isa T,d)
        @test d == map(T,evaluate_xc(pbe,Float64(r);sigma=Float64(s),derivatives=0:2))
        @test ForwardDiff.derivative(x -> evaluate_xc(pbe,x;sigma=s,derivatives=0).energy_density,r) ≈ d.vrho
        @test ForwardDiff.derivative(x -> evaluate_xc(pbe,r;sigma=x,derivatives=0).energy_density,s) ≈ d.vsigma
    end
    @test evaluate_xc(pbe,uconvert(u"Å^-3",.3u"bohr^-3");
                      sigma=uconvert(u"Å^-8",.1u"bohr^-8")).energy_density ≈
          evaluate_xc(pbe,.3;sigma=.1).energy_density

    for f in (lda,pbe,XCFunctional(:pbe0),XCFunctional(:b3lyp),XCFunctional(:kt2))
        x = [.31,.11]
        data(y,o) = evaluate_xc(f,y[1];sigma=y[2],derivatives=o)
        energy(y) = data(y,0).energy_density
        v(y) = (firsts = data(y,1); [firsts.vrho,firsts.vsigma])
        second(y) = (seconds = data(y,2); [seconds.v2rho2,seconds.v2rhosigma,seconds.v2sigma2])
        d = data(x,0:2)
        H = [d.v2rho2 d.v2rhosigma;d.v2rhosigma d.v2sigma2]
        @test ForwardDiff.gradient(energy,x) ≈ v(x)
        @test ForwardDiff.hessian(energy,x) ≈ H
        @test ForwardDiff.jacobian(v,x) ≈ H
        # Both independent central-difference routes give the mixed field.
        for h in (1e-4,2e-5)
            grad_fd = (energy(x + [0,h])-energy(x - [0,h]))/(2h)
            @test grad_fd ≈ d.vsigma atol=4e-9
            @test (v(x+[h,0])[2]-v(x-[h,0])[2])/(2h) ≈ d.v2rhosigma atol=2e-8
            @test (v(x+[0,h])[1]-v(x-[0,h])[1])/(2h) ≈ d.v2rhosigma atol=2e-8
        end
        if m5_has_third(f)
            d = data(x,3)
            third = [d.v3rho3 d.v3rho2sigma;d.v3rho2sigma d.v3rhosigma2;
                     d.v3rhosigma2 d.v3sigma3]
            @test ForwardDiff.jacobian(second,x) ≈ third
            @test ForwardDiff.jacobian(y -> ForwardDiff.jacobian(v,y),x) ≈ third[[1,2,2,3],:]
            @test ForwardDiff.jacobian(y -> ForwardDiff.hessian(energy,y),x) ≈ third[[1,2,2,3],:]
            for (i,direction) in enumerate(([1.,0.],[0.,1.]))
                h = 2e-5
                @test (second(x+h*direction)-second(x-h*direction))/(2h) ≈ third[:,i] atol=2e-7
            end
        else
            @test_throws ArgumentError ForwardDiff.jacobian(second,x)
        end
        @test_throws ArgumentError ForwardDiff.derivative(t -> data([t,x[2]],3).v3rho3,x[1])
    end
end

function m5_grid(bounds,n;metric=:exact,T=Float64,units=u"bohr")
    axes = map(bounds) do b
        positions = [T(ustrip(units,v*u"bohr"))*units for v in b]
        ElementGridVectorLobatto(T,ElementVector(positions...),n)
    end
    return ElementGridArray(axes...;mass_matrix=metric,tail_correction=true)
end

# Independent Gauss-Legendre integration of represented linear polynomials.
function m5_reference(f,bounds,orbital,trial,grad_orbital,grad_trial; order=14)
    points,weights = gausslegendre(order)
    E = action = 0.
    for e in Iterators.product(map(b -> collect(zip(b[1:end-1],b[2:end])),bounds)...)
        centers = map(ab -> (ab[1]+ab[2])/2,e)
        widths = map(ab -> (ab[2]-ab[1])/2,e)
        for i in Iterators.product(ntuple(_ -> eachindex(points),3)...)
            r = centers .+ widths .* map(j -> points[j],i)
            w = prod(widths .* map(j -> weights[j],i))
            c,t = orbital(r),trial(r)
            rho = 2abs2(c)
            g = 4 .* real.(conj(c) .* grad_orbital)
            d = evaluate_xc(f,rho;sigma=sum(abs2,g))
            E += w*d.energy_density
            action += w*(d.vrho*conj(t)*c+2d.vsigma*sum(g .* (conj.(grad_trial).*c .+ conj(t).*grad_orbital)))
        end
    end
    return E,action
end

@testset "Weak semilocal XC, shared nodes, units and orbital variations" begin
    bounds = ([-1.,-.2,.8],[-.65,.52],[-.9,.05,.6])
    a = (.08+.03im,-.04,.02im)
    b = (-.025im,.015,-.03)
    c(r) = .43+.17im+sum(r.*a)
    t(r) = .2-.03im+sum(r.*b)
    for metric in (:exact,:lumped), f in (XCFunctional(:lda),XCFunctional(:pbe))
        grid = m5_grid(bounds,3;metric)
        ψ = QuantumState(grid,map(c,grid))
        δ = QuantumState(grid,map(t,grid))
        perturb(s) = QuantumState(grid,ψ.psi+s.*δ.psi)
        q = (6,7,8)
        op = xc_operator(f,ψ;quadrature=q)
        action = m5_energy(braket(δ,op*ψ))
        e(s) = m5_energy(xc_energy(f,perturb(s);quadrature=q))
        er,wr = m5_reference(f,bounds,c,t,a,b)
        @test e(0.) ≈ er atol=1e-12
        @test action ≈ wr atol=1e-12
        @test action ≈ conj(m5_energy(braket(ψ,op*δ))) atol=1e-13
        @test m5_d(e,0.,1) ≈ 4real(action) atol=1e-13
        for h in (1e-4,1e-5)
            @test (e(h)-e(-h))/(2h) ≈ 4real(action) atol=1e-8
        end
        samples = xc_density(ψ;quadrature=q)
        @test all(s -> minimum(s.rho) > 0,samples)
        for cell in samples
            points = Iterators.product(cell.coordinates...)
            @test cell.rho ≈ map(r -> 2abs2(c(r)),points)
            for d in 1:3
                @test cell.gradient[d] ≈ map(r -> 4real(conj(c(r))*a[d]),points)
            end
        end
        @test sum(cell -> sum(cell.rho .* (reshape(cell.weights[1],:,1,1) .*
                   reshape(cell.weights[2],1,:,1) .* reshape(cell.weights[3],1,1,:))),samples) ≈
              2real(braket(ψ,ψ)) # Lobatto n=3 also integrates this quadratic exactly.

        # Unitary rotation of a two-orbital block and a global phase.
        u,v = QuantumState(grid,(ψ.psi+im.*δ.psi)/sqrt(2)),QuantumState(grid,(im.*ψ.psi+δ.psi)/sqrt(2))
        @test xc_energy(f,(u,v);quadrature=q) ≈ xc_energy(f,(ψ,δ);quadrature=q)
        @test xc_energy(f,QuantumState(grid,exp(.6im).*ψ.psi);quadrature=q) ≈ e(0.)*u"hartree"
        ang = m5_grid(bounds,3;metric,units=u"Å")
        scale = ustrip(u"Å",1u"bohr")
        ψ_ang = QuantumState(ang,ψ.psi ./ scale^(3/2))
        @test xc_energy(f,ψ_ang;quadrature=q) ≈ e(0.)*u"hartree"

        # Analytic pointwise chain rule integrated with the XC rule. rho and
        # sigma have nonzero higher derivatives along the orbital direction.
        total2 = total3 = 0.
        action_derivative = 0.0im
        third = m5_has_third(f)
        for cell in samples
            for (I,r) in zip(CartesianIndices(cell.rho),Iterators.product(cell.coordinates...))
                p,z = c(r),t(r)
                g = collect(4 .* real.(conj(p) .* a))
                g1 = collect(4 .* real.(conj(z) .* a .+ conj(p) .* b))
                g2 = collect(8 .* real.(conj(z) .* b))
                x = [4real(conj(p)*z),2dot(g,g1)]
                y = [4abs2(z),2(dot(g1,g1)+dot(g,g2))]
                d = evaluate_xc(f,cell.rho[I];sigma=cell.sigma[I],derivatives=1:(third ? 3 : 2))
                H = [d.v2rho2 d.v2rhosigma;d.v2rhosigma d.v2sigma2]
                w = prod(cell.weights[k][I[k]] for k in 1:3)
                total2 += w*(dot(x,H*x)+dot([d.vrho,d.vsigma],y))
                dv,ds = H*x
                dg = 2 .* (ds .* g .+ d.vsigma .* g1)
                action_derivative += w*(dv*conj(z)*p+sum(dg .* (conj.(b).*p .+ conj(z).*a)))
                if third
                    r1,s1 = x
                    total3 += w*(d.v3rho3*r1^3+3d.v3rho2sigma*r1^2*s1+
                                 3d.v3rhosigma2*r1*s1^2+d.v3sigma3*s1^3+
                                 3dot(y,H*x)+6d.vsigma*dot(g1,g2))
                end
            end
        end
        coeff(s) = m5_energy(real(braket(δ,xc_operator(f,perturb(s);quadrature=q)*perturb(s))))
        fixed_trial(s) = m5_energy(braket(δ,xc_operator(f,perturb(s);quadrature=q)*ψ))
        @test m5_d(real ∘ fixed_trial,0.,1) ≈ real(action_derivative) atol=2e-13
        @test m5_d(imag ∘ fixed_trial,0.,1) ≈ imag(action_derivative) atol=2e-13
        @test m5_d(e,0.,2) ≈ total2 atol=2e-13
        @test 4m5_d(coeff,0.,1) ≈ total2 atol=2e-13
        if third
            @test m5_d(e,0.,3) ≈ total3 atol=2e-13
            @test 4m5_d(coeff,0.,2) ≈ total3 atol=2e-13
        end
    end
    grid32 = m5_grid(bounds,3;T=Float32)
    ψ = QuantumState(grid32,map(r -> ComplexF32(c(r)),grid32))
    f = XCFunctional(:pbe)
    @test m5_energy(xc_energy(f,ψ)) isa Float32
    @test eltype((xc_operator(f,ψ)*ψ).psi) === ComplexF32
    derivative = ForwardDiff.derivative(0f0) do x
        m5_energy(xc_energy(f,QuantumState(grid32,(1+x).*ψ.psi)))
    end
    @test derivative isa Float32

    cell = first(xc_density(ψ))
    w = reshape(cell.weights[1],:,1,1) .* reshape(cell.weights[2],1,:,1) .* reshape(cell.weights[3],1,1,:)
    r(t) = cell.rho .* (1+t)
    s(t) = cell.sigma .* (1+t)^2
    from_density(t) = m5_energy(xc_energy(f;rho=r(t),sigma=s(t),weights=w))
    local_values = evaluate_xc(f,cell;derivatives=1)
    @test ForwardDiff.derivative(from_density,0f0) ≈
        sum(w .* (cell.rho .* local_values.vrho + 2cell.sigma .* local_values.vsigma))
end

@testset "Restricted DFT electronic structure and hybrid energy accounting" begin
    he = isolated_system([Atom(:He,zeros(3).*u"bohr")])
    h2 = isolated_system([Atom(:H,[0.,0.,z].*u"bohr") for z in (-.7,.7)])
    he_bounds = [-6.,-2.,-.5,0.,.5,2.,6.]
    mol_bounds = [-7.,-3.,-1.,0.,1.,3.,7.]
    he_grid = m5_grid((he_bounds,he_bounds,he_bounds),5)
    h2_grid = m5_grid((mol_bounds,mol_bounds,mol_bounds),5)
    options = (; maxiter=150,damping=.7,energy_tol=nothing,overlap_tol=nothing,
                residual_tol=2e-5,verbosity=0,local_options=(;quadrature=8),xc_quadrature=8)
    @test_throws ArgumentError dft(he;grid=he_grid,nuclear_potential=Gygi(a=2.),functional=:lda,charge=1)
    for (system,grid,nuclear_potential,shift) in
        ((he,he_grid,Gygi(a=2.),-1.),(h2,h2_grid,Harrison(c=.4),-.8))
        for f in (:lda,:pbe,:pbe0)
            r = dft(system;grid,nuclear_potential,functional=f,shift,options...)
            @test r.solver.converged
            @test r.solver.energies[1] < 0u"hartree"
            @test r.solver.diagnostics.residual <= 2e-5u"hartree"
            e = r.solver.energy
            @test e.total ≈ e.kinetic+e.external+e.hartree+e.semilocal_xc+e.exchange
            @test r.total_energy ≈ e.total+r.nuclear_repulsion
            @test r.nuclear_repulsion ≈ (system === he ? 0. : inv(1.4))*u"hartree"
            @test e.nuclear_attraction == e.external
            if f === :pbe0
                @test e.exchange == 0.25 * e.unscaled_exchange
            else
                @test r.solver.diagnostics.applications.occupied_exchange == 0
                @test r.solver.diagnostics.applications.trial_exchange == 0
                @test iszero(e.exchange) && isnothing(e.unscaled_exchange)
            end
        end
    end

    grid = he_grid
    nuclear_potential = Gygi(a=2.)
    initial = gaussian_orbitals(grid,(CartesianGaussian((0.,0.,0.),2.),))
    H = HamiltonOperator(LocalPotential(NuclearPotential(he,nuclear_potential);quadrature=8))
    sd = SlaterDeterminant(initial)
    hf = hf_energy_components(H,sd)
    ks = dft_energy_components(H,sd;functional=:pbe0,xc_quadrature=8)
    @test ks.unscaled_exchange ≈ hf.exchange
    @test ks.hartree ≈ hf.hartree
    @test ks.semilocal_xc ≈ xc_energy(XCFunctional(:pbe0),sd;quadrature=8)
    pbeh = kohn_sham_operator(H,sd;functional=:pbe0,xc_quadrature=8)
    semilocal = xc_operator(XCFunctional(:pbe0),sd;quadrature=8)
    ψ = only(sd)
    expected = fock_operator(H,sd)*ψ + semilocal*ψ + .75*(exchange_operator(sd)*ψ)
    @test (pbeh*ψ).psi ≈ expected.psi
    initial_options = (; initial_orbitals=initial,initial=:noninteracting,
                        initialization_options=(;residual_tol=5e-6,maxiter=240))
    io = IOBuffer()
    nested = dft(he;grid,nuclear_potential,functional=:pbe,strategy=:nested_scf,
                 initial_options...,merge(options,(; verbosity=1,io))...)
    @test nested.solver.converged
    @test nested.solver.diagnostics.initialization.status == :converged
    @test occursin("DFT sweep",String(take!(io)))
    early = dft(he;grid,nuclear_potential,functional=:pbe,initial_orbitals=initial,
                extra_potential=(x,y,z)->.02,merge(options,(;maxiter=0))...)
    @test early.solver.status == :maxiter
    @test early.solver.energy.additional_external ≈ .04u"hartree"
end
