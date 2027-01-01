include("../../examples/magnetic-models.jl")
using HKQM: export_vtk, plot_current, unit

function magnetic_ring(number;iterations=120,aspect=number == 4 ? .8 : 1.,sweep=false,
                       nelements=2,npoints=6,array_type=Array)
    nelements >= 2 && iseven(nelements) ||
        throw(ArgumentError("use an even element count to include the central flux face"))
    grid = ElementGridSymmetricBox(12u"bohr";nelements,npoints,array_type,tail_correction=true,
                                  tgrid=AuxiliaryGrid(Float64,(0,.5,2,8,32),(8,8,8,8)))
    model = ring_model(grid,number;aspect)
    options = (;shift=-4.5,damping=.45,verbosity=0,maxiter=1800,
                energy_tol=nothing,subspace_tol=nothing,residual_tol=2e-7)
    ref = rhf(model.h,2length(model.seeds);grid,initial_states=model.seeds,options...)
    println((; number,aspect,status=ref.status,iterations=ref.iterations,energy=ref.energy.total,
             residual=ref.diagnostics.residual,energies=ref.energies))
    ref.converged || return (;grid,model,ref,response=nothing)
    respond(n) = uniform_magnetic_response(ref;direction=(0,0,1),
                                           iterations=n,shift=options.shift,damping=options.damping)
    if sweep
        for n in (5,40,240)
            trial = respond(n)
            println((; number,aspect,diagnostics=last(trial.history),
                     xi_zz=magnetizability(trial)[3]))
        end
    end
    response = respond(iterations)
    return (; grid,model,ref,response)
end

function export_magnetic_ring(directory,number;backend=nothing,kwargs...)
    model = magnetic_ring(number;kwargs...)
    isnothing(model.response) && return model
    r = model.response
    j = current_response(r)
    p = current_response(r;component=:paramagnetic)
    a = current_response(r;component=:diamagnetic)
    orbital = current_response(r;orbital=1)
    signed = azimuthal_current(j,(0,0,1))
    density = electron_density(model.ref)
    flux = current_flux(j;axis=:y,position=0u"bohr",
                        ranges=((0u"bohr",6u"bohr"),(-6u"bohr",6u"bohr")))
    println((; ring=number,response=last(r.history),moment=magnetizability(r),
             continuity=current_continuity(j),flux,azimuthal_range=extrema(get_values(signed))))
    mkpath(directory)
    base = joinpath(directory,"ring-$number")
    divergence = ScalarField(j.grid,ustrip(j.scale) .* current_divergence(j);
                             unit=unit(j)/u"bohr")
    export_vtk(base*".vtr";fields=(;density,response_Bz=j,paramagnetic_Bz=p,diamagnetic_Bz=a,
                 orbital1_Bz=orbital,azimuthal_Bz=signed,divergence_Bz=divergence),
                 metadata=(;method=:RHF,wells=model.model.centers))
    if !isnothing(backend)
        fig,_,_ = plot_current(r;circulation=:signed,centers=model.model.centers)
        backend.save(base*".png",fig)
        fig3,_,_ = plot_current(orbital;dimension=3,centers=model.model.centers)
        backend.save(base*"-orbital.png",fig3)
    end
    return model
end

if abspath(PROGRAM_FILE) == @__FILE__
    if "--plot" in ARGS
        @eval import CairoMakie
    end
    backend = "--plot" in ARGS ? CairoMakie : nothing
    sweep = "--response-sweep" in ARGS
    directory = get(ENV,"HKQM_MAGNETIC_OUTPUT","magnetic-output")
    npoints = parse(Int,get(ENV,"HKQM_MAGNETIC_NPOINTS","6"))
    nelements = parse(Int,get(ENV,"HKQM_MAGNETIC_ELEMENTS","2"))
    for number in (6,4)
        export_magnetic_ring(directory,number;backend,sweep,npoints,nelements)
    end
    if "--square" in ARGS
        magnetic_ring(4;aspect=1.,sweep,npoints,nelements)
    end
end
