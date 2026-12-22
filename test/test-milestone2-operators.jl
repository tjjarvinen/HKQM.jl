using FastGaussQuadrature: gausslegendre

@testset "Grid metric, Lobatto stiffness and projected potentials" begin
    x = ElementGridVectorLobatto(ElementGridLobatto(-1.,0.,2),ElementGridLobatto(0.,2.,2))
    y = ElementGridVectorLobatto(ElementGridLobatto(-2.,1.,2))
    z = ElementGridVectorLobatto(ElementGridLobatto(0.,2.,2))
    q = AuxiliaryGrid(Float64,(0,1,6),4)
    exact = ElementGridArray(x,y,z; tgrid=q,mass_matrix=:exact)
    lumped = ElementGridArray(x,y,z; tgrid=q)
    mx = [2 1 0;1 6 2;0 2 4]/6
    my = [2 1;1 2]/2
    mz = [2 1;1 2]/3
    sx = [1 -1 0;-1 1.5 -.5;0 -.5 .5]
    sy = [1 -1;-1 1]/3
    sz = [1 -1;-1 1]/2
    @test exact.stiffness[1] ≈ sx
    u0 = map(r -> 1+r[1]+im*r[2],exact)
    v0 = map(r -> r[1]*r[3]+r[1]+im*(2-r[2]),exact)
    for grid in (exact,lumped)
        Mx,My,Mz = grid === exact ? (mx,my,mz) :
            map(a -> Diagonal(vec(sum(a;dims=1))), (mx,my,mz))
        M = kron(Mz,My,Mx)
        T = (kron(Mz,My,sx)+kron(Mz,sy,Mx)+kron(sz,My,Mx))/2
        u,v = QuantumState(grid,u0),QuantumState(grid,v0)
        K = HamiltonOperatorFreeParticle()
        @test braket(u,v) ≈ dot(vec(u0),M*vec(v0))
        @test integrate(grid,map(r -> 1+r[1],grid)) ≈ 27
        @test ustrip(braket(u,K,v)) ≈ dot(vec(u0),T*vec(v0))
        @test braket(u,K,v) ≈ conj(braket(v,K,u))
        @test kinetic_expectation(u) ≈ braket(u,K,u)
        @test real(kinetic_expectation(u)) > 0u"hartree"
        @test (LocalPotential((x,y,z)->3.)*v).psi ≈ 3v0
        block = [2im*u,v+3u]
        orthonormalize!(block)
        @test [braket(a,b) for a in block,b in block] ≈ I
    end
    u,v = QuantumState(exact,u0),QuantumState(exact,v0)
    @test_throws ArgumentError u + QuantumState(lumped,v0)
    @test_throws ArgumentError braket(u,QuantumState(lumped,v0))

    # Assemble an independent P1 load with explicit shape functions and
    # scatter indices. A callable polynomial includes terms the nodal field
    # cannot represent, and supports a complex adjoint.
    f(x,y,z) = 2+x^2+im*y*z
    nodes,weights = gausslegendre(5)
    B = zeros(ComplexF64,length(exact),length(exact))
    inds = LinearIndices(size(exact))
    for (e,(a,b)) in enumerate(((-1.,0.),(0.,2.)))
        el = vec(inds[e:e+1,:,:])
        for (i,j,k) in Iterators.product(1:5,1:5,1:5)
            t = (1 .+ (nodes[i],nodes[j],nodes[k]))./2
            phi = kron([1-t[3],t[3]],[1-t[2],t[2]],[1-t[1],t[1]])
            val = f(a+(b-a)*t[1],-2+3t[2],2t[3])
            B[el,el] .+= ((b-a)*6/8*weights[i]*weights[j]*weights[k]*val) .* (phi*phi')
        end
    end
    M = kron(mz,my,mx)
    V = LocalPotential(f;quadrature=4,batch_size=2)
    U = LocalPotential((x,y,z) -> x+y;unit=NoUnits)
    @test vec((V*v).psi) ≈ M\(B*vec(v0))
    @test braket(u,V,v) ≈ braket(V'*u,v)
    @test ((V*U)*v).psi ≈ (V*(U*v)).psi
    @test !isapprox(((V*U)*v).psi,(LocalPotential((x,y,z)->f(x,y,z)*(x+y);quadrature=4)*v).psi)
    @test (V*v).psi ≈ (LocalPotential(f;quadrature=4)*v).psi
    field = ScalarOperator(exact,map(r -> 2+r[1]*r[3],exact);unit=u"hartree")
    @test_throws ArgumentError adjoint(field)
    complex_field = LocalPotential(ScalarOperator(exact,(1+im).*field.vals;unit=u"hartree"))
    @test braket(u,complex_field,v) ≈ braket(complex_field'*u,v)
    @test (LocalPotential(field)*v).psi ≈ (LocalPotential((x,y,z)->2+x*z)*v).psi
    @test_throws ArgumentError LocalPotentialWorkspace(LocalPotential(f;max_workspace_bytes=16),exact,v0)
    workspace = LocalPotentialWorkspace(V,exact,v0)
    @test_throws ArgumentError apply_potential!(v0,V,exact,v0,workspace)
    out = similar(v0)
    @test apply_potential!(out,V,exact,v0,workspace) ≈ (V*v).psi

    derivative(t) = begin
        s = QuantumState(exact,(1+im*t).*v0)
        p = LocalPotential((x,y,z)->(1+t)*(x^2+2))
        real(ustrip(braket(s,p,s) + braket(s,HamiltonOperatorFreeParticle(),s)))
    end
    @test ForwardDiff.derivative(derivative,.2) ≈
        (derivative(.200001)-derivative(.199999))/2e-6 rtol=2e-8
end

@testset "Leading auxiliary tail load and units" begin
    @test length(default_auxiliary_grid(Float32).nodes) == 124
    @test eltype(default_auxiliary_grid(Float32,u"Å").nodes) <: Unitful.AbstractQuantity
    @test length(default_auxiliary_grid(Float64;rule=:historical).nodes) == 96
    rule = AuxiliaryGrid(Float64,(0.,.5,2.,8.,32.).*u"bohr^-1",8)
    grids = [ElementGridSymmetricBox(ustrip(length,4u"bohr")*length,1,4;
                                      tgrid=rule,mass_matrix)
             for length in (u"bohr",u"Å"), mass_matrix in (:exact,:lumped)]
    f = map(r -> (1+im)*exp(-sum(abs2,r)),grids[1,1])
    for grid in grids
        M = kron(grid.exact_mass[3],grid.exact_mass[2],grid.exact_mass[1])
        T = last(grid.auxiliary_bounds)
        b,b0 = similar(f),similar(f)
        for k in (0.,.6)
            apply_helmholtz!(b,f,grid,k;tail_correction=true)
            apply_helmholtz!(b0,f,grid,k)
            @test vec(b-b0) ≈ (pi/T^2).*(M*vec(f)) rtol=2e-11
            @test project_load!(b,grid) ≈ apply_helmholtz(grid,f,k;tail_correction=true)
        end
        p = apply_poisson(grid,f;tail_correction=true)
        @test p ≈ apply_helmholtz(grid,f,0.;tail_correction=true)
        ∂(k,tail) = real(sum(apply_helmholtz(grid,f,k;tail_correction=tail)))
        @test ForwardDiff.derivative(k->∂(k,true),.6) ≈ ForwardDiff.derivative(k->∂(k,false),.6)
        @test ForwardDiff.derivative(t -> sum(abs2,apply_poisson(grid,(1+im*t).*f;
            tail_correction=true)),.4) ≈ .8sum(abs2,p)
    end
    @test first(grids[2,1].Ttensor).nodes ≈
          ustrip(u"Å^-1",1u"bohr^-1").*first(grids[1,1].Ttensor).nodes
    for j in 1:2
        bohr = helmholtz_equation(QuantumState(grids[1,j],f),0.7u"bohr^-1";tail_correction=true)
        angstrom = helmholtz_equation(QuantumState(grids[2,j],f),0.7u"bohr^-1";tail_correction=true)
        @test bohr.psi ≈ uconvert(unit(bohr),angstrom).psi
    end
    explicit = AuxiliaryGrid([1.,2.],[1.,1.])
    @test_throws ArgumentError ElementGridSymmetricBox(4.,1,2;tgrid=explicit,tail_correction=true)
end

@testset "Unitful kinetic and legacy Gaussian kinetic regression" begin
    # The legacy harmonic ground state has the Gaussian form and a known
    # full-space gradient energy. Compare equivalent native length units.
    q = AuxiliaryGrid(Float64,(0.,1.,4.,16.).*u"bohr^-1",4)
    results = map((u"bohr",u"Å")) do length_unit
        L = uconvert(length_unit,14u"bohr")
        grid = ElementGridSymmetricBox(L,4,8;tgrid=q,mass_matrix=:exact)
        a = ustrip(length_unit^-2,0.5u"bohr^-2")
        s = normalize!(QuantumState(grid,map(r -> exp(-a*sum(abs2,r)),grid)))
        potential = LocalPotential((x,y,z)->(-2exp(-a*(x*x+y*y+z*z)))*u"hartree")
        return (kinetic_expectation(s),braket(s,potential,s))
    end
    @test results[1][1] ≈ 0.75u"hartree" atol=1e-4u"hartree"
    @test results[1][1] ≈ results[2][1]
    @test results[1][2] ≈ results[2][2]
end
