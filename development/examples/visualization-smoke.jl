# Run `julia --project development/examples/visualization-smoke.jl [output.vtr]`.
# To render plots, load CairoMakie, GLMakie or WGLMakie before including the file.
import HKQM
using HKQM: UnitfulAtomic, @u_str, export_vtk, plot_grid, plot_scalar_field, plot_vector_field,
            plot_wave_function, plot_current, plot_current!
using HKQM.HelmholtzKernel, HKQM.QuantumSystem

function visualization_fixture()
    # Eight elements, each with nine Lobatto nodes, give 65 unique nodes per
    # axis. Kernel quadrature is deliberately minimal for this display fixture.
    rule = AuxiliaryGrid([0.0],[1.0])
    axes = map((4,5,3)) do radius
        edges = range(-Float64(radius),Float64(radius);length=9) .* u"bohr"
        ElementGridVectorLobatto(ElementVector(edges...),9)
    end
    grid = ElementGridArray(axes...;tgrid=rule)
    scalar = ScalarField(grid,(x,y,z) -> x+2y-3z;unit=u"hartree")
    state = QuantumState(grid,(x,y,z) -> complex(x-2y,3z+y))
    xyz = grid.r
    components = ntuple(3) do i
        [(-y,x,z/4)[i]*exp(-(x*x+2y*y+3z*z)/8) for x in xyz[1],y in xyz[2],z in xyz[3]]
    end
    current = CurrentField(grid,components;metadata=(;kind=:response,direction=(0,0,1),
                           orbitals=(1,3),component=:total,parameter_scale=ATOMIC_MAGNETIC_FIELD),
                           scale=ATOMIC_CURRENT/ATOMIC_MAGNETIC_FIELD)
    return (;grid,scalar,state,current)
end

function visualization_smoke(path;backend=nothing,compress=true)
    d = visualization_fixture()
    file = export_vtk(path;fields=(;d.scalar,d.state,d.current,
                      circulation=azimuthal_current(d.current)),compress,
                      metadata=(;fixture=:manufactured))
    if !isnothing(backend)
        fig,ax,_ = plot_current(d.current;plane=:xy,stride=4,circulation=:signed)
        plot_current!(ax,d.current;plane=:xy,stride=8,color=:black)
        stem = splitext(file)[1]
        backend.save(stem*".png",fig)
        f,_,_ = plot_wave_function(d.state;mode=:isosurface,component=:imag,levels=(1.0,))
        backend.save(stem*"-isosurface.png",f)
    end
    return file
end

if abspath(PROGRAM_FILE) == @__FILE__
    println(visualization_smoke(isempty(ARGS) ? "hkqm-visualization.vtr" : only(ARGS)))
end
