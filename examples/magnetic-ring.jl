include("magnetic-models.jl")
include("current-export.jl")

function magnetic_ring(number;iterations=120,aspect=number == 4 ? .8 : 1.,sweep=false)
    grid = magnetic_model_grid(;radius=6,order=6)
    model = ring_model(grid,number;aspect)
    options = (;shift=-4.5,damping=.45,verbosity=0,maxiter=1800,
                energy_tol=nothing,overlap_tol=nothing,residual_tol=2e-7)
    ref = rhf(model.h,model.seeds;options...)
    println((; number,aspect,status=ref.status,iterations=ref.iterations,energy=ref.energy.total,
             residual=ref.diagnostics.residual,energies=ref.energies))
    ref.converged || return (;grid,model,ref,response=nothing)
    respond(n) = uniform_magnetic_response(model.h,ref;direction=(0,0,1),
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

function export_magnetic_ring(directory,number;plots=false,kwargs...)
    model = magnetic_ring(number;kwargs...)
    isnothing(model.response) && return model
    r = model.response
    j = current_response(r)
    p = current_response(r;component=:paramagnetic)
    a = current_response(r;component=:diamagnetic)
    orbital = current_response(r;orbital=1)
    signed = azimuthal_current(j,(0,0,1))
    native_bohr = HKQM.QuantumSystem.coulomb_scale(j.grid,eltype(j.grid.weights))
    density = (2native_bohr^3) .* density_operator(model.ref.occupied).vals
    # Positive x half-plane, from the origin to the upper grid boundary.
    flux = current_flux(j,2,2;elements=(2:2,1:2))
    println((; ring=number,response=last(r.history),moment=magnetizability(r),
             continuity=current_continuity(j),flux,azimuthal_range=extrema(signed)))
    mkpath(directory)
    base = joinpath(directory,"ring-$number")
    export_current_vtr(base*".vtr",j.grid;
        fields=(; density,response_Bz=j,paramagnetic_Bz=p,diamagnetic_Bz=a,orbital1_Bz=orbital,
                 azimuthal_Bz=signed,divergence_Bz=current_divergence(j)),
        metadata=merge(r.metadata,(; method=:RHF,wells=model.model.centers,
                                  magnetic_field_scale=r.parameter_scale,
                                  field_units=j.scale,density_units="electrons/bohr³",
                                  azimuthal_units=j.scale,divergence_units=j.scale/1u"bohr")))
    if plots
        fig,_ = plot_current(j;stride=1,glyphscale=4,circulation_axis=(0,0,1))
        save(base*".png",fig)
        fig3,_ = plot_current_3d(orbital;stride=2)
        save(base*"-orbital.png",fig3)
    end
    return model
end

if abspath(PROGRAM_FILE) == @__FILE__
    plots = "--plot" in ARGS
    plots && include("current-makie.jl")
    sweep = "--response-sweep" in ARGS
    directory = get(ENV,"HKQM_MAGNETIC_OUTPUT","magnetic-output")
    for number in (6,4)
        export_magnetic_ring(directory,number;plots,sweep)
    end
    if "--square" in ARGS
        magnetic_ring(4;aspect=1.,sweep)
    end
end
