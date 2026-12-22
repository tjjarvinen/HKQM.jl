using LinearAlgebra
using ForwardDiff
using UnitfulAtomic
include("kernel-reference.jl")

const GreenKernel = HelmholtzKernel

@testset "Analytic Gaussian blocks" begin
    x = ElementGridLegendre(-0.2,0.6,3)
    y = ElementGridLobatto(0.1,1.3,4)
    for (a,b,t) in ((x,y,1e-6), (x,y,1.7),
                    (x,ElementGridLobatto(0.6,1.1,3),18.0),
                    (x,ElementGridLegendre(1.0,1.7,2),1.2))
        ref = [reference_entry(a,b,t,i,j) for i in eachindex(a), j in eachindex(b)]
        block = GreenKernel.evaluate_K_block(a,b,t)
        @test all(isfinite,block)
        @test maximum(abs, block-ref) < 3e-15
        @test norm(block-ref)/norm(ref) < 3e-13
        @test block ≈ transpose(GreenKernel.evaluate_K_block(b,a,t))
    end
    @test GreenKernel.evaluate_K_block(x,y,0) ≈ get_weight(x)*get_weight(y)'
    @test_throws ArgumentError GreenKernel.evaluate_K_block(x,y,-1)

    make_element(offset) = ElementGridLobatto(offset,offset+0.5,16)
    shifted = make_element(2.0^30)
    ordinary = make_element(0.)
    block = GreenKernel.evaluate_K_block(shifted,shifted,90)
    @test all(isfinite,block)
    @test block ≈ block' atol=3e-16
    @test block == GreenKernel.evaluate_K_block(ordinary,ordinary,90)
    ref = reference_entry(ordinary,ordinary,90,7,9)
    @test ref ≈ reference_entry(ordinary,ordinary,90,7,9;rtol=big"1e-19") rtol=2e-14
    @test block[7,9] ≈ ref rtol=2e-12
    for bits in (128,512)
        @test GreenKernel.evaluate_K_block(ordinary,ordinary,90;precision=bits) ≈ block rtol=2e-13
    end

    high = ElementGridLobatto(2.0^30,2.0^30+0.5,32)
    guarded = GreenKernel.evaluate_K_block(high,high,90;precision=128)
    @test all(isfinite,guarded)
    @test guarded ≈ GreenKernel.evaluate_K_block(high,high,90;precision=512) rtol=2e-13

    grid = ElementGridVectorLobatto(ElementVector(0.,0.4,1.), 3)
    a,b = grid.elements
    localranges = (1:3,3:5)
    assembled = zeros(5,5)
    for (m,elem) in enumerate((a,b)), (n,other) in enumerate((a,b))
        assembled[localranges[m],localranges[n]] .+= GreenKernel.evaluate_K_block(elem,other,1.2)
    end
    @test GreenKernel.evaluate_K_matrix(grid,grid,1.2) ≈ assembled
    leg = ElementGridVectorLegendre(ElementVector(-0.3,0.9),4)
    @test GreenKernel.evaluate_K_matrix(grid,leg,1.2) ≈ GreenKernel.evaluate_K_matrix(leg,grid,1.2)'

    q = AuxiliaryGrid(Float64,(0,1,16),4)
    bits = precision(BigFloat)
    serial = build_kernel_tensor_1d(grid,q; precision=128,ntasks=1)
    for _ in 1:2
        threaded = build_kernel_tensor_1d(grid,q; precision=128,ntasks=2)
        @test threaded.Tmat == serial.Tmat
        @test precision(BigFloat) == bits
    end
end

@testset "Auxiliary grid and mass matrices" begin
    @test_throws ArgumentError AuxiliaryGrid(Float64,(0,2,1),2)
    @test_throws ArgumentError AuxiliaryGrid(Float64,(0,Inf),2)
    @test_throws ArgumentError AuxiliaryGrid([0.,1.],[1.,0.])
    @test_throws ArgumentError AuxiliaryGrid([1.,1.],[1.,1.])

    axis = ElementGridVectorLobatto(ElementVector(0.,1.,3.),2)
    @test Matrix(GreenKernel.axis_mass_matrix(axis)) ≈ [2 1 0;1 6 2;0 2 4]/6
    @test get_weight(axis) ≈ [0.5,1.5,1.0]
    single = ElementGridVectorLobatto(ElementVector(0.,1.),2)
    @test Matrix(GreenKernel.axis_mass_matrix(single)) ≈ [2 1;1 2]/6
    @test get_weight(single) ≈ [0.5,0.5]

    for makegrid in (ElementGridVectorLegendre,ElementGridVectorLobatto)
        g = makegrid(ElementVector(-0.3,0.2,1.4),5)
        M = zeros(length(g),length(g))
        for (elem,inds) in zip(g.elements,GreenKernel.element_ranges(g))
            a,b = BigFloat.(element_bounds(elem))
            basis = [reference_basis(elem,i) for i in eachindex(elem)]
            localM = [quadgk(x -> basis[i](x)*basis[j](x),a,b;
                             rtol=big"1e-25",atol=big"1e-26")[1]
                      for i in eachindex(elem), j in eachindex(elem)]
            M[inds,inds] .+= localM
        end
        @test isposdef(Symmetric(M))
        if makegrid === ElementGridVectorLegendre
            @test M ≈ Diagonal(get_weight(g)) atol=2e-16
        else
            @test M ≈ GreenKernel.axis_mass_matrix(g)
        end
    end

    q = AuxiliaryGrid([0.,1.,3.],[0.2,1.,2.])
    leg = ElementGridVectorLegendre(ElementVector(-1.,1.),3)
    g = ElementGridArray(axis,leg,single; tgrid=q,mass_matrix=:exact)
    A = kron(Matrix(GreenKernel.axis_mass_matrix(single)),
             Diagonal(get_weight(leg)),Matrix(GreenKernel.axis_mass_matrix(axis)))
    poly = map(r -> 1+r[1]+2r[2]^2-3r[3],g)
    for coeffs in (poly, (1+2im).*poly)
        load = reshape(A*vec(coeffs),size(g))
        @test dot(vec(coeffs),vec(load)) ≈ dot(vec(coeffs),A*vec(project_load!(copy(load),g)))
        @test project_load!(load,g) ≈ coeffs
    end
    @test ForwardDiff.derivative(λ -> sum(project_load!(reshape(A*vec(λ.*poly),size(g)),g)),1.) ≈ sum(poly)
    f = ones(size(g))
    @test apply_helmholtz(g,f,0.) == apply_poisson(g,f)
    without_zero = map(g.Ttensor) do K
        GreenKernel.KernelTensor1D(K.nodes[2:end],K.weights[2:end],K.Tmat[:,:,2:end])
    end
    @test apply_helmholtz!(similar(f),f,g.Ttensor...,1e-10) ≈
          apply_poisson!(similar(f),f,without_zero...) rtol=1e-14
    @test_throws ArgumentError apply_helmholtz(g,f,-1.)
    @test_throws ArgumentError apply_poisson!(zeros(Float32,size(g)),f,g.Ttensor...)
    other = build_kernel_tensor_1d(leg,AuxiliaryGrid([0.,1.,3.],[0.3,1.,2.]))
    @test_throws ArgumentError apply_poisson!(similar(f),f,g.Ttensor[1],other,g.Ttensor[3])
    q.nodes[2] = 2.
    @test g.Ttensor[2].nodes[2] == 1.
    mixed = ElementGridArray(leg,leg,leg;tgrid=AuxiliaryGrid(Float32,(0,1,3),3),kernel_type=Float32)
    @test eltype(first(mixed.Ttensor).Tmat) == Float32
    @test eltype(apply_poisson(mixed,ones(Float32,size(mixed)))) == Float64
    @test_throws DimensionMismatch apply_poisson!(zeros(1,1,1),f,g.Ttensor...)
    ref = apply_poisson!(similar(f),f,g.Ttensor...)
    @test apply_poisson!(f,f,g.Ttensor...) == ref
end

@testset "Promoted source and Helmholtz parameter" begin
    solutions = Dict()
    for T in (Float32,Float64), mass_matrix in (:lumped,:exact)
        q = AuxiliaryGrid(T,(0,1,5,20),6)
        g = ElementGridSymmetricBox(T,T(4)*u"bohr",1,4; tgrid=q,mass_matrix)
        a = map(r -> exp(-sum(abs2,r)),g)
        b = map(r -> (1+r[2])*exp(-sum(abs2,r)/2),g)
        k = T(0.8)
        tolerance = T == Float32 ? 3e-6 : 8e-13
        for equation in (apply_poisson, (g,f) -> apply_helmholtz(g,f,k))
            pa,pb = equation(g,a),equation(g,b)
            @test eltype(pa) == T
            complex_result = equation(g,complex.(a,b))
            @test eltype(complex_result) == Complex{T}
            @test complex_result ≈ complex.(pa,pb) rtol=tolerance
            @test eltype(equation(g,Float64.(a))) == Float64
            d = ForwardDiff.derivative(λ -> sum(equation(g,a .+ λ.*b)), T(0.3))
            @test d ≈ sum(pb) rtol=tolerance
            c = ForwardDiff.derivative(T(0.3)) do λ
                sum(abs2,equation(g,complex.(a,λ.*b)))
            end
            @test c ≈ T(0.6)*sum(abs2,pb) rtol=tolerance
        end
        @test eltype(apply_helmholtz(g,a,Float64(k))) == Float64
        solutions[T,mass_matrix] = (apply_poisson(g,a),apply_helmholtz(g,a,k))

        dload = zeros(T,size(g))
        for (i,t) in pairs(q.nodes)
            axes = map(K -> K.Tmat[:,:,i],g.Ttensor)
            kw = -k/(2t^2)*exp(-k^2/(4t^2))
            dload .+= reshape((T(2)/sqrt(T(pi))*q.weights[i]*kw) .*
                      (kron(axes[3],axes[2],axes[1])*vec(a)),size(a))
        end
        ref = sum(project_load!(dload,g))
        d = ForwardDiff.derivative(k) do κ
            state = QuantumState(g,a,u"bohr^-2")
            sum(helmholtz_equation(state,κ*u"bohr^-1").psi)
        end
        @test d ≈ ref rtol=tolerance
        step = cbrt(eps(T))
        fd = (sum(apply_helmholtz(g,a,k+step))-sum(apply_helmholtz(g,a,k-step)))/(2step)
        @test d ≈ fd rtol=(T == Float32 ? 2e-4 : 2e-8)
        @test apply_helmholtz(g,a,T(1e-5)) ≈ apply_poisson(g,a) rtol=1e-6
    end
    for mode in (:lumped,:exact), i in 1:2
        @test solutions[Float32,mode][i] ≈ solutions[Float64,mode][i] rtol=3e-6
    end
    q = AuxiliaryGrid(BigFloat,(0,1,5),3)
    g = ElementGridSymmetricBox(BigFloat,big"2.0",1,2;tgrid=q,mass_matrix=:exact)
    @test eltype(apply_poisson(g,ones(BigFloat,size(g)))) == BigFloat
end

@testset "Unitful wrappers and diagnostics" begin
    bounds = (0.,1.,6.,20.,80.,256.)
    q = AuxiliaryGrid(Float64,bounds .* u"bohr^-1",10)
    build(unit_length) = ElementGridSymmetricBox(uconvert(unit_length,6u"bohr"),1,7;
                                                 tgrid=q,mass_matrix=:exact)
    bohr, angstrom = build(u"bohr"), build(u"Å")
    length_ratio = ustrip(u"Å",1u"bohr")
    center = (0u"bohr",0.15u"bohr",0u"bohr")
    alpha = 1u"bohr^-2"
    pb = poisson_accuracy(bohr;alpha,center,arrays=true)
    pa = poisson_accuracy(angstrom;alpha,center,arrays=true)
    @test pb.metadata.field_unit == u"bohr^-1"
    @test pb.metadata.auxiliary_bounds == collect(bounds)
    @test sum(pb.metadata.auxiliary_counts) == length(pb.metadata.auxiliary_nodes)
    @test pb.metrics.max_absolute_error > 0
    @test pb.metrics.integrated_reference ≈ sqrt(2/π)
    @test pb.data.numerical ≈ pa.data.numerical .* length_ratio
    @test pb.data.reference ≈ pa.data.reference .* length_ratio
    at_node = poisson_accuracy(bohr; arrays=true)
    @test at_node.data.reference[4,4,4] ≈ 2/sqrt(π)

    for (grid,p) in ((bohr,pb),(angstrom,pa))
        charge = ScalarOperator(grid,-p.data.source;unit=u"e_au")
        res = electric_potential(charge)
        @test unit(res) == u"hartree"
        @test res.vals ≈ -pb.data.numerical
        @test electric_potential(uconvert(u"C",charge)).vals ≈ res.vals
    end
    hb = helmholtz_accuracy(bohr;alpha,center,k=1.2u"bohr^-1",arrays=true)
    ha = helmholtz_accuracy(angstrom;alpha,center,k=1.2u"bohr^-1",arrays=true)
    @test hb.data.numerical ≈ ha.data.numerical
    for (grid,h) in ((bohr,hb),(angstrom,ha))
        state = QuantumState(grid,h.data.source,unit(grid)^-2)
        sol = helmholtz_equation(state,1.2u"bohr^-1")
        @test unit(sol) == NoUnits
        @test sol.psi ≈ hb.data.numerical
        @test h.metrics.relative_l2_error > 0
        @test h.metadata.k ≈ ustrip(unit(grid)^-1,1.2u"bohr^-1")
    end
    @test poisson_accuracy(bohr).data === nothing
    @test occursin("Poisson accuracy",sprint(show,pb))
    @test_throws ArgumentError poisson_accuracy(bohr;alpha=0)
end

@testset "Resolved full-space benchmarks" begin
    q = AuxiliaryGrid(Float64,(0.,0.125,0.5,2.,8.,32.,128.,512.,2048.,8192.),
                              (20,18,18,16,12,10,10,10,10))
    axis = ElementGridVectorLobatto(ElementVector(-6.,-3.,0.,3.,6.),16)
    grid = ElementGridArray(axis,axis,axis; tgrid=q,mass_matrix=:exact)
    @test grid.Ttensor[1] === grid.Ttensor[2] === grid.Ttensor[3]
    for diagnostic in (poisson_accuracy(grid), helmholtz_accuracy(grid;k=1.))
        m = diagnostic.metrics
        @test m.max_absolute_error < 1e-6
        @test m.relative_l2_error < 1e-6
        @test m.integrated_error < 1e-6
    end
end
