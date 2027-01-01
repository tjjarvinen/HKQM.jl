# Optional smoke test in an environment containing HKQM and a Makie backend.
using Test
backend = if "--glmakie" in ARGS
    @eval import GLMakie
    GLMakie
elseif "--wglmakie" in ARGS
    @eval import WGLMakie
    WGLMakie
else
    @eval import CairoMakie
    CairoMakie
end

include("../development/examples/visualization-smoke.jl")
const M8Ext = Base.get_extension(HKQM,:HKQMMakieExt)

@testset "Milestone 8 Makie extension with $(nameof(backend))" begin
    @test M8Ext !== nothing
    d = visualization_fixture()
    @test size(d.grid) == (65,65,65)
    fig,ax,plot = plot_scalar_field(d.scalar;plane=:xz,position=1.1u"bohr",
                                    colormap=:plasma,colorrange=(-15,15),stride=3)
    layer = HKQM.plot_scalar_field!(ax,d.scalar;plane=:xz,position=1.1u"bohr",mode=:contour,
                                    levels=[1.0],color=:white)
    @test layer !== plot
    spec = M8Ext.slice_spec(d.grid,:xz,1.1u"bohr",nothing)
    @test spec.normal == 2 && spec.location == d.grid.r[2][spec.index]
    @test occursin("y =",ax.title[])
    indices = [1:3:65; 65]
    x,z = (d.grid.r[i][indices] for i in (1,3))
    @test plot[1][] == [first(x); (x[1:end-1] .+ x[2:end]) ./ 2; last(x)]
    @test plot[2][] == [first(z); (z[1:end-1] .+ z[2:end]) ./ 2; last(z)]
    @test plot[3][] ≈ get_values(d.scalar)[indices,spec.index,indices]
    _,_,wave = plot_wave_function(d.state;plane=:yz,position=0,component=:imag,stride=4)
    ix = findfirst(iszero,d.grid.r[1])
    @test wave[3][] ≈ imag.(d.state.psi[ix,1:4:65,1:4:65])
    @test_throws ArgumentError plot_wave_function(d.state)
    _,_,iso = plot_wave_function(d.state;mode=:isosurface,component=:imag,levels=(.83,),stride=4)
    @test iso !== nothing
    _,_,grid_plot = plot_grid(d.grid;plane=:xy,position=0)
    @test grid_plot !== nothing
    _,_,glyph = plot_current(d.current;plane=:xy,position=0,stride=4,circulation=:signed)
    @test glyph !== nothing
    _,_,glyph3d = plot_vector_field(d.current;dimension=3,stride=8,scale=:direction)
    @test glyph3d !== nothing
    _,_,stream = plot_current(d.current;mode=:streamlines,plane=:xy,stride=4,density=.5)
    @test stream !== nothing
    _,a,_ = plot_current(d.current;circulation=:diatropic,centers=[(0,0,0)])
    @test occursin("axis",a.title[])
    local_grid = ElementGridSymmetricBox(4u"bohr";nelements=1,npoints=3,
                 tgrid=AuxiliaryGrid([0.0],[1.0]))
    h = HamiltonOperator(LocalPotential((x,y,z)->-2.0))
    H = MagneticHamiltonian(h,local_grid;magnetic_field=(0,0,.1))
    s = QuantumState(local_grid,(x,y,z)->exp(-(x*x+y*y+z*z)))
    result = eigensolve(H,s;maxiter=0,verbosity=0)
    _,_,from_result = plot_current(result;orbital=[1],component=:diamagnetic)
    @test from_result !== nothing
    reference = eigensolve(h,s;maxiter=0,verbosity=0,energy_tol=nothing,
                           residual_tol=nothing,subspace_tol=nothing,exterior_energy=nothing)
    response = uniform_magnetic_response(reference;direction=(0,0,1),iterations=0,reference_tol=100)
    _,_,from_response = plot_current(response;orbital=[1],component=:paramagnetic)
    @test from_response !== nothing
    directory = get(ENV,"HKQM_VISUAL_TEST_OUTPUT",mktempdir())
    mkpath(directory)
    if nameof(backend) === :CairoMakie
        file = visualization_smoke(joinpath(directory,"cairo.vtr");backend)
        @test isfile(splitext(file)[1]*".png")
        @test isfile(splitext(file)[1]*"-isosurface.png")
    elseif "--glmakie" in ARGS
        file = joinpath(directory,"glmakie.png")
        backend.save(file,fig)
        screen = display(fig)
        @test isfile(file)
        backend.closeall()
    else
        file = joinpath(directory,"wglmakie.html")
        backend.Page(exportable=true,offline=true)
        backend.save(file,fig)
        @test isfile(file)
    end
end
