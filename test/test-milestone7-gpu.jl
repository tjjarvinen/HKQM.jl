using Test
isdefined(@__MODULE__,:m6_storage) || include("milestone6-device.jl")
isdefined(@__MODULE__,:magnetic_model_grid) || include("../development/examples/magnetic-models.jl")
isdefined(@__MODULE__,:m6_resident) || (m6_resident(a) = !HKQM.HelmholtzKernel.on_cpu(a))

@testset "Milestone 7 magnetic device parity ($m6_device_info)" begin
    Q = HKQM.QuantumSystem
    for T in (Float32,Float64), metric in (:exact,:lumped)
        c = magnetic_model_grid(;radius=4,order=4,metric,T)
        g = ElementGridArray(c;array_type=m6_storage)
        B = (zero(T),zero(T),T(.1))
        function action(grid)
            h = gaussian_well(grid)
            s = only(gaussian_orbitals(grid,(CartesianGaussian((0,0,0),1),)))
            m = MagneticHamiltonian(h,grid,uniform_vector_potential(B))
            return (m*s).psi,current_density(m,s)
        end
        a,j = action(c)
        b,k = action(g)
        @test m6_resident(b) && all(m6_resident,k.components)
        @test eltype(b) === Complex{T}
        tol = T === Float32 ? 3f-5 : 2e-12
        @test Array(b) ≈ a rtol=tol
        @test all(isapprox(Array(y),x;atol=tol) for (x,y) in zip(j.components,k.components))
    end

    grid = magnetic_model_grid(;radius=4,order=4)
    gpu = ElementGridArray(grid;array_type=m6_storage)
    opts = (;shift=-4,damping=.7,verbosity=0,maxiter=650,residual_tol=5e-7,
             energy_tol=nothing,overlap_tol=nothing)
    for id in (nothing,:pbe0)
        cpu_xc,gpu_xc = isnothing(id) ? (nothing,nothing) : m6_functionals(id)
        function run(g,xc)
            h = gaussian_well(g)
            seed = gaussian_orbitals(g,(CartesianGaussian((0,0,0),1),))
            d = (0.,0.,1.)
            m = MagneticHamiltonian(h,g,uniform_vector_potential(.12 .* d))
            solve(H,s) = isnothing(xc) ? rhf(H,s;opts...) : dft(H,s;functional=xc,opts...)
            ref = solve(h,seed)
            finite = solve(m,ref.occupied)
            @test ref.converged && finite.converged
            if !isnothing(xc) && !all(c -> 2 in c.derivatives,xc_metadata(xc).components)
                @test_throws ArgumentError uniform_magnetic_response(h,ref;direction=d,
                                                                     iterations=1,functional=xc)
                return finite,nothing
            end
            r = uniform_magnetic_response(h,ref;direction=d,iterations=25,
                                          shift=-4,damping=.7,functional=xc)
            return finite,r
        end
        c,cr = run(grid,cpu_xc)
        g,gr = run(gpu,gpu_xc)
        @test m6_resident(only(g.occupied).psi)
        @test g.energy.total ≈ c.energy.total atol=5e-8u"hartree"
        if !isnothing(cr) && !isnothing(gr)
            @test all(m6_resident,current_response(gr).components)
            @test m6_resident(only(response_states(gr)).psi)
            @test last(gr.history).tangent_orthogonality < 1e-10
            for (a,b) in zip(current_response(cr).components,current_response(gr).components)
                @test Array(b) ≈ a atol=2e-8
            end
        end
        isnothing(cpu_xc) || close(cpu_xc)
        isnothing(gpu_xc) || close(gpu_xc)
    end
end
