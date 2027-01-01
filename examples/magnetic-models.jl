# %% [markdown]
# # External potentials shared by the magnetic examples
#
# The flagship uses an external potential specified by Gaussian wells.
# The same constructors also supply smaller models for the magnetic
# regression tests and historical benchmarks.

# %%
import HKQM
using HKQM: @u_str, UnitfulAtomic, ustrip, unit, NoUnits
using HKQM.HelmholtzKernel, HKQM.QuantumSystem

# %% [markdown]
# ## Build the potential on the grid's coordinate scale
#
# The model takes centers in bohr, exponents in bohr⁻² and depths in
# hartree. A local potential callable receives stripped grid coordinates,
# so convert those coordinates to bohr before evaluating the model.

# %%
function bohr_in_grid(grid, T)
    return unit(grid) == NoUnits ? one(T) : T(ustrip(unit(grid), one(T) * u"bohr"))
end

function gaussian_well(grid; centers=((0, 0, 0),), depth=7, exponents=(0.25, 0.35, 0.4))
    T = eltype(get_weight(grid))
    native_bohr = bohr_in_grid(grid, T)
    well_depth = T(depth)
    axis_exponents = T.(exponents)

    function potential(x, y, z)
        position = (x, y, z) ./ native_bohr
        wells = sum(centers) do center
            displacement = position .- center
            exp(-sum(axis_exponents .* abs2.(displacement)))
        end
        return -well_depth * wells
    end

    return HamiltonOperator(LocalPotential(potential))
end

# %% [markdown]
# ## Place the wells and seed the occupied orbitals
#
# The six-center model uses a symmetric seed and the first cosine and
# sine harmonics around the ring. Their relative signs give the trial
# space the angular structure needed for three occupied spatial orbitals.

# %%
function ring_model(grid, number; radius=2.2, aspect=number == 4 ? 0.8 : 1.0, make_seeds=true)
    number in (4, 6) || throw(ArgumentError("ring must have four or six wells"))
    rotation = number == 4 ? π / 4 : 0
    angles = 2π .* (0:number-1) ./ number .+ rotation
    centers = [(radius * cos(angle), aspect * radius * sin(angle), 0.0) for angle in angles]

    h = gaussian_well(grid; centers, depth=5, exponents=(0.65, 0.65, 0.85))
    make_seeds || return (; h, centers)

    symmetric = ones(number)
    cosine = cos.(angles)
    sine = sin.(angles)
    weights = number == 4 ? (symmetric, cosine) : (symmetric, cosine, sine)
    combinations = map(weights) do coefficients
        [CartesianGaussian(center, 0.75; coefficient)
         for (center, coefficient) in zip(centers, coefficients)]
    end
    seeds = gaussian_orbitals(grid, combinations)
    return (; h, seeds, centers)
end

# %% [markdown]
# ## Reproduce the magnetic regression models
#
# These helpers retain the compact grid and harmonic trap used by the
# analytical checks.

# %%
function magnetic_model_grid(;
    radius=5, order=6, metric=:exact, T=Float64, storage=Array, fractions=(-1, 0, 1),
)
    edges = map(x -> T(radius * x) * u"bohr", fractions)
    axis = ElementGridVectorLobatto(T, ElementVector(edges...), order)
    auxiliary = AuxiliaryGrid(T, (0, 0.5, 2, 8, 32), (8, 8, 8, 8))
    return ElementGridArray(
        axis, axis, axis; array_type=storage, tgrid=auxiliary,
        mass_matrix=metric, tail_correction=true,
    )
end

function harmonic_model(grid, frequencies=(1.0, 1.0, 1.0); offset=5.0)
    native_bohr = bohr_in_grid(grid, eltype(get_weight(grid)))
    potential(x, y, z) = sum(abs2, frequencies .* (x, y, z) ./ native_bohr) / 2 - offset
    h = HamiltonOperator(LocalPotential(potential))
    seed = gaussian_orbitals(grid, (CartesianGaussian((0, 0, 0), 0.5),))
    return h, seed
end
