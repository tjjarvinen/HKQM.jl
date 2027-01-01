# %% [markdown]
# # Induced current in a six-center Gaussian ring
#
# Six attractive wells stand in for the ring's external potential. Six
# electrons fill three spatial orbitals. We first converge a field-free HF
# or DFT reference, then differentiate its response to a uniform field and
# measure the induced charge current through a cut in the ring.

# %%
include("magnetic-models.jl")
using HKQM: export_vtk, plot_current, uconvert, MiB
using LinearAlgebra: BLAS, I, norm

# %% [markdown]
# ## Assemble the calculation
#
# The default 12-bohr box uses an even number of elements to place an
# element face at y = 0. Start with `magnetic_ring(; plan=true)` for a
# storage estimate, or select `nelements=4, npoints=9, iterations=105`
# for the example shown in the tutorial.
#
# A fixed number of residual updates produces a directional derivative.
# Check the tangent as well as the primal residual before using the field.
# To study iteration error, keep the grid fixed and repeat with more updates.

# %%
function magnetic_ring(;
    method=:dft, functional=:b3lyp, initial_states=nothing,
    box=12u"bohr", nelements=16, npoints=9, T=Float64, array_type=Array,
    mass_matrix=:exact, precision=256, kernel_type=T, tgrid=default_auxiliary_grid(T),
    tail_correction=true, budget=nothing,
    shift=-4.5, damping=0.45, maxiter=500, residual_tol=2e-7, scf_options=(;),
    direction=(0, 0, 1), origin=(0, 0, 0), iterations=120,
    response_shift=-3, response_damping=0.55, response_tol=2e-6, response_options=(;),
    flux_outer=box / 2, flux_z=box / 2, components=false,
    directory=nothing, vtk=true, backend=nothing, plan=false,
)
    method in (:rhf, :dft) || throw(ArgumentError("choose :rhf or :dft"))
    nelements >= 2 && iseven(nelements) ||
        throw(ArgumentError("use an even element count for the central flux face"))

    # Keep the grid and solver settings with the measured output.
    println((;
        method, box, nelements, npoints, T, precision, kernel_type, mass_matrix,
        auxiliary_count=length(tgrid.nodes), tail_correction, direction, origin,
        shift, damping, maxiter, residual_tol, iterations, response_shift,
        response_damping, response_tol, flux_outer, flux_z,
        julia=VERSION, threads=Threads.nthreads(), blas_threads=BLAS.get_num_threads(),
    ))
    grid = ring_stage(:grid) do
        ElementGridSymmetricBox(
            T, box; nelements, npoints, array_type, mass_matrix, precision,
            kernel_type, tgrid, tail_correction,
        )
    end
    println((; nodes=size(grid)))

    # Complex SCF storage is a lower planning proxy. A response field has
    # a real and imaginary component, each with a primal and tangent lane.
    electron_count = 6
    memory_options = (; method, electron_count, budget,
                      xc_quadrature=get(scf_options, :xc_quadrature, nothing))
    println(estimate_memory(grid; maxiter, memory_options...))
    complex_estimate = estimate_memory(grid; coefficient_type=Complex{T}, memory_options...)
    println("Response planning proxy: ", complex_estimate)
    println((; response_field_MiB=length(grid) * 4 * sizeof(T) / MiB))
    flush(stdout)
    plan && return (; grid)

    # Construct the well potential and seed its occupied angular states.
    # An earlier result on the same grid can supply the occupied block.
    model = ring_stage(:model_and_seeds) do
        ring_model(grid, 6; make_seeds=isnothing(initial_states))
    end
    seed = isnothing(initial_states) ? model.seeds : initial_states
    controls = merge(
        (; shift, damping, maxiter, residual_tol, verbosity=0,
           energy_tol=nothing, subspace_tol=nothing),
        scf_options,
    )
    reference = ring_stage(:scf) do
        if method === :rhf
            rhf(model.h, electron_count; grid, initial_states=seed, controls...)
        else
            dft(model.h, electron_count; grid, initial_states=seed, functional, controls...)
        end
    end

    bound = report_ring_reference(reference)
    if !isconverged(reference) || !bound || iszero(iterations)
        return (; grid, ref=reference, response=nothing, residual_check=false)
    end

    # Vary the specified field direction about the field-free reference.
    response = ring_stage(:response) do
        uniform_magnetic_response(
            reference; direction, origin, iterations, shift=response_shift,
            damping=response_damping, response_options...,
        )
    end
    final = last(response.history)
    residual_check = max(final.primal_residual, final.tangent_residual) <= response_tol
    println((; residual_check, response_tol))

    # Keep the diagnostics from every response attempt. Export only fields
    # that satisfy the residual tolerance.
    current = ring_stage(:analysis) do
        ring_analysis(response, flux_outer, flux_z; components)
    end
    if residual_check && !isnothing(directory)
        name = method === :rhf ? "rhf" : string(functional isa Symbol ? functional : :dft)
        save_ring_outputs(directory, name, reference, response, current, model.centers; vtk, backend)
    end
    return (; grid, ref=reference, response, residual_check)
end

# %% [markdown]
# ## Check the field-free reference
#
# Negative occupied energies indicate binding relative to the zero
# exterior potential. A converged occupied block is also required for
# response. Its overlap matrix should be close to identity, and small
# amplitudes at the outer faces help diagnose whether the box is wide enough.

# %%
function ring_boundary(state)
    values = get_values(state)
    return maximum(1:3) do axis
        lower = selectdim(values, axis, 1)
        upper = selectdim(values, axis, size(values, axis))
        max(maximum(abs, lower), maximum(abs, upper))
    end
end

function report_ring_reference(reference)
    states = get_states(reference)
    energies = orbital_energies(reference)
    bound = all(energy -> energy < 0u"hartree", energies)
    overlap = [braket(left, right) for left in states, right in states]

    println((;
        status=reference.status,
        reference.iterations,
        energy=electronic_energy(reference),
        residual=reference.diagnostics.residual,
        energies,
        bound,
        occupation=fill(2, length(states)),
        orthogonality=norm(overlap - I),
        boundary_max=map(ring_boundary, states),
    ))
    if reference isa DFTResult
        println(reference.functional)
    end
    flush(stdout)
    return bound
end

# %% [markdown]
# ## Measure the current through an element face
#
# The cut lies at y = 0 and spans x from 0 to the chosen outer endpoint.
# Its normal points along +y. With the default +z perturbation, negative
# net flux is consistent with clockwise circulation. The positive and negative
# parts below split the normal flux. Azimuthal circulation is a separate
# local projection of the vector field.
#
# The total includes paramagnetic and diamagnetic terms, and each spatial
# orbital contributes according to its occupation. The optional checks
# verify both ways of adding up the current.

# %%
function ring_flux(current, x_outer, z_outer; component=:net)
    ranges = ((0u"bohr", x_outer), (-z_outer, z_outer))
    flux = current_flux(current; axis=:y, position=0u"bohr", ranges, component)
    return uconvert(u"nA/T", flux)
end

function relative_current_error(total, first_part, second_part)
    values = get_values(total)
    first_values = get_values(first_part)
    second_values = get_values(second_part)
    difference = maximum(1:3) do axis
        norm(values[axis] .- first_values[axis] .- second_values[axis])
    end
    return difference / maximum(norm, values)
end

function ring_analysis(response, flux_outer, flux_z; components)
    current = current_response(response)
    println((;
        response_status=response.status,
        initial=first(response.history),
        final=last(response.history),
        flux=ring_flux(current, flux_outer, flux_z),
        positive=ring_flux(current, flux_outer, flux_z; component=:positive),
        negative=ring_flux(current, flux_outer, flux_z; component=:negative),
        moment=orbital_magnetic_moment(current),
        continuity=current_continuity(current),
    ))

    if components
        component_error = relative_current_error(
            current,
            current_response(response; component=:paramagnetic),
            current_response(response; component=:diamagnetic),
        )
        orbital_error = relative_current_error(
            current,
            current_response(response; orbital=1),
            current_response(response; orbital=[2, 3]),
        )
        signed = azimuthal_current(current, response.metadata.direction)
        println((;
            component_relative_error=component_error,
            orbital_relative_error=orbital_error,
            azimuthal_range=extrema(get_values(signed)),
        ))
    end

    return current
end

# %% [markdown]
# ## Save fields and make a midplane view
#
# VTK retains the complete nodal data and physical scales. The plot displays
# arrows in the z = 0 plane, colored by signed azimuthal response. Mark the
# well centers so the flow can be read against the geometry.

# %%
function save_ring_plot(backend, path, current, centers, method)
    signed = azimuthal_current(current, current.metadata.direction)
    extent = maximum(abs, get_values(signed))
    limits = (-extent, extent)
    title = "$(uppercase(method)) current response at z = 0 bohr"

    figure, axis, _ = plot_current(
        current; circulation=:signed, centers, colormap=:balance, colorrange=limits,
        figure=(; size=(780, 600)), axis=(; title),
    )
    backend.xlims!(axis, -4, 4)
    backend.ylims!(axis, -4, 4)
    backend.Colorbar(
        figure[1, 2]; colormap=:balance, limits,
        label="Azimuthal response ($(unit(current)))",
    )
    return backend.save(path, figure)
end

function save_ring_outputs(directory, name, reference, response, current, centers; vtk, backend)
    mkpath(directory)
    base = joinpath(directory, "ring-$name")

    if vtk
        ring_stage(:export) do
            final = last(response.history)
            export_vtk(
                base * ".vtr";
                fields=(; density=electron_density(reference), response=current),
                metadata=(;
                    method=name,
                    iterations=final.sweep,
                    status=response.status,
                    final.primal_residual,
                    final.tangent_residual,
                ),
            )
        end
    end

    if !isnothing(backend)
        ring_stage(:plot) do
            save_ring_plot(backend, base * ".png", current, centers, name)
        end
    end
end

# %% [markdown]
# ## Track the computational cost
#
# Report wall time for each stage. The resident-memory number is the peak
# for the process so far. The logical storage estimate later in the example
# serves a separate purpose when planning a larger calculation.

# %%
function ring_stage(f, stage)
    println((; stage_start=stage))
    flush(stdout)

    result = @timed f()

    println((; stage, seconds=result.time, process_peak_MiB=Sys.maxrss() / MiB))
    flush(stdout)
    return result.value
end

# %% [markdown]
# ## Explore a result interactively
#
# Start with the tutorial settings below. Compare net fluxes on the
# same cut before changing the element degree or the box. The two residuals
# in the last response sweep distinguish the field-free calculation from
# the magnetic derivative.
#
# ```julia
# result = magnetic_ring(; nelements=4, npoints=9, iterations=105)
# result.residual_check || error("check the response before using its current")
# last(result.response.history)
# current = current_response(result.response)
# ring_flux(current, 6u"bohr", 6u"bohr")
# ```

# %% [markdown]
# ## Run as a script
#
# The smoke mode builds a 15³ grid and runs a few SCF sweeps. Use it to
# check the setup before requesting a magnetic response. Select `--vtk`
# to save the complete fields or `--plot` for a CairoMakie figure.

# %%
if abspath(PROGRAM_FILE) == @__FILE__
    plot_requested = "--plot" in ARGS
    vtk_requested = "--vtk" in ARGS
    backend = nothing
    if plot_requested
        import CairoMakie
        backend = CairoMakie
    end

    smoke = "--smoke" in ARGS
    setting(key, default) = parse(typeof(default), get(ENV, "HKQM_RING_" * key, string(default)))
    box_length = setting("BOX", 12.0)
    output_directory = if vtk_requested || plot_requested
        get(ENV, "HKQM_RING_OUTPUT", "magnetic-output")
    end

    magnetic_ring(;
        method="--rhf" in ARGS ? :rhf : :dft,
        plan="--plan" in ARGS,
        components="--components" in ARGS,
        functional=Symbol(get(ENV, "HKQM_RING_FUNCTIONAL", "b3lyp")),
        nelements=setting("ELEMENTS", smoke ? 2 : 16),
        npoints=setting("POINTS", smoke ? 8 : 9),
        box=box_length * u"bohr",
        maxiter=setting("MAXITER", smoke ? 5 : 500),
        iterations=setting("ITERATIONS", smoke ? 0 : 120),
        response_shift=setting("RESPONSE_SHIFT", -3.0),
        response_damping=setting("RESPONSE_DAMPING", 0.55),
        scf_options=(; verbosity=setting("VERBOSITY", 0)),
        flux_outer=setting("FLUX_OUTER", box_length / 2) * u"bohr",
        flux_z=setting("FLUX_Z", box_length / 2) * u"bohr",
        directory=output_directory,
        vtk=vtk_requested,
        backend,
    )
end
