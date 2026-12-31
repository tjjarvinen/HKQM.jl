function point_repulsion(nuclei)
    total = zero(first(nuclei).center[1])
    for i in eachindex(nuclei), j in 1:i-1
        a,b = nuclei[i],nuclei[j]
        r = hypot((a.center .- b.center)...)
        isfinite(r) && r > 0 ||
            throw(ArgumentError("invalid point nuclear separation between atoms $j and $i"))
        total += a.Z*b.Z/r
    end
    return total*u"hartree"
end

"""
    nuclear_repulsion(system_or_potential)

Point nuclear repulsion in hartree. Only physical nuclei enter the pair
sum, regardless of electron-attraction regularization.
"""
nuclear_repulsion(system::AbstractSystem) = point_repulsion(nuclear_geometry(system))
nuclear_repulsion(v::NuclearPotential) = point_repulsion(v.nuclei)

"""
    electronic_configuration(system; charge=nothing, electron_count=nothing)

Resolve the physical integer charge (neutral by default) and explicitly
treated electron count. An override supplied alone can select a reduced
count. Explicit charge and count together must agree. Supported occupations
are one electron or a positive even count.
"""
function electronic_configuration(system::AbstractSystem;kwargs...)
    return electronic_configuration(nuclear_geometry(system);kwargs...)
end

function electronic_configuration(nuclei;charge=nothing,electron_count=nothing)
    Z = sum(n -> n.Z,nuclei)
    for (name,value) in (("charge",charge),("electron_count",electron_count))
        isnothing(value) || (value isa Integer && !(value isa Bool) && typemin(Int) < value <= typemax(Int)) ||
            throw(ArgumentError("$name must be a representable integer"))
    end
    Q = isnothing(charge) ? 0 : Int(charge)
    all_electrons = Base.checked_sub(Z,Q)
    N = isnothing(electron_count) ? all_electrons : Int(electron_count)
    if !isnothing(charge) && N != all_electrons
        throw(ArgumentError("electron_count disagrees with sum(Z) − charge"))
    end
    N > 0 || throw(ArgumentError("electronic structure requires at least one electron"))
    N == 1 || iseven(N) || throw(ArgumentError("odd multi-electron occupation ($N electrons) is unsupported"))
    return (; nuclear_charge=Z,charge=Q,electron_count=N,all_electron_count=all_electrons,
            occupation=N == 1 ? 1 : 2,occupied_count=N == 1 ? 1 : N÷2,
            electron_model=N == all_electrons ? :all_electron : :explicit_electron_count)
end

function validate_nuclear_grid(v,grid)
    require_lobatto(grid)
    bounds = map(axis -> map(bohr_value,element_bounds(axis)),Tuple(grid.elements))
    for n in v.nuclei
        all(i -> bounds[i][1] < n.center[i] < bounds[i][2],1:3) ||
            throw(ArgumentError("nucleus $(n.index) (Z=$(n.Z)) at $(n.center) bohr must be inside grid bounds $bounds bohr; provide padding on all faces"))
    end
    return grid
end

function grid_potential(v::NuclearPotential,grid)
    validate_nuclear_grid(v,grid)
    return bind_atomic_field(v,grid)
end

"""
    CartesianGaussian(center, alpha; angular=(0,0,0), coefficient=1)

Sample `coefficient * (r-center)^angular * exp(-alpha*|r-center|²)`.
Centers use bohr or Unitful lengths, `alpha` uses bohr⁻², and `angular`
holds three nonnegative integer powers. Use s and Cartesian p terms for
simple shells or group several terms to form molecular guesses.
"""
struct CartesianGaussian{P,T,C}
    center::P
    alpha::T
    angular::NTuple{3,Int}
    coefficient::C
    function CartesianGaussian(center,alpha;angular=(0,0,0),coefficient=1)
        xyz = bohr_center(center)
        a = positive_parameter(alpha,"orbital Gaussian exponent")
        length(angular) == 3 && all(l -> l isa Integer && l >= 0,angular) ||
            throw(ArgumentError("Gaussian angular powers must be three nonnegative integers"))
        coefficient isa Number && isfinite(coefficient) ||
            throw(ArgumentError("Gaussian coefficient must be finite"))
        return new{typeof(xyz),typeof(a),typeof(coefficient)}(xyz,a,Tuple(Int.(angular)),coefficient)
    end
end

function (g::CartesianGaussian)(x,y,z)
    dx,dy,dz = (x,y,z) .- g.center
    l,m,n = g.angular
    return g.coefficient * dx^l * dy^m * dz^n * exp(-g.alpha*(dx^2+dy^2+dz^2))
end

"""
    gaussian_orbitals(grid, orbitals)

Build metric-orthonormal trial states. Each orbital is a Cartesian Gaussian
or a nonempty collection of terms to sum, in the desired orbital order.
Rank loss raises an error. Real guesses use the grid's precision.
"""
function gaussian_orbitals(grid,orbitals)
    require_lobatto(grid)
    T = eltype(grid.weights)
    u = unit(grid)
    scale = u == NoUnits ? one(T) : T(ustrip(u"bohr",one(T)*u))
    states = map(collect(orbitals)) do orbital
        terms = orbital isa CartesianGaussian ? (orbital,) : Tuple(orbital)
        !isempty(terms) && all(t -> t isa CartesianGaussian,terms) ||
            throw(ArgumentError("each orbital needs at least one CartesianGaussian term"))
        R = any(g -> g.coefficient isa Complex,terms) ? Complex{T} : T
        QuantumState(grid,sample_grid(r -> R(sum(g -> g((scale .* r)...),terms)),grid))
    end
    return orthonormalize!(states)
end

function atomic_seed_terms(nuclei,n,T)
    core(g) = CartesianGaussian(g.center,T(g.Z)^2/2)
    if length(nuclei) == 1
        g = only(nuclei)
        n == 1 && return (core(g),)
        s = CartesianGaussian(g.center,T(g.Z)^2/16)
        n == 2 && return (core(g),s)
        if n == 5
            p = ntuple(i -> CartesianGaussian(g.center,T(g.Z)^2/24;angular=ntuple(j -> Int(i==j),3)),3)
            return (core(g),s,p...)
        end
    elseif n == 1
        return (map(core,nuclei),)
    end
    throw(ArgumentError("provide initial_orbitals for this shell or molecular occupied block"))
end

"""
A result for an isolated AtomsBase geometry. `solver` is the underlying
`EigensolveResult`, `RHFResult` or `DFTResult`, with its existing diagnostics and history.
All three energy fields carry hartree units.
"""
struct IsolatedResult{S,C,P,E,N,T}
    solver::S
    configuration::C
    nuclear_potential::P
    electronic_energy::E
    nuclear_repulsion::N
    total_energy::T
end

function require_nuclear_potential(potential)
    isnothing(potential) && throw(ArgumentError("choose a nuclear model with nuclear_potential, for example Gygi(a=2.0)"))
    return potential
end

function isolated_inputs(system,grid,potential,charge,electron_count)
    require_nuclear_potential(potential)
    v = potential isa NuclearModel ? NuclearPotential(system,potential) : potential
    v isa NuclearPotential || throw(ArgumentError("supply a nuclear model or resolved NuclearPotential"))
    if potential isa NuclearPotential
        geometry = nuclear_geometry(system)
        length(v.nuclei) == length(geometry) && all(zip(v.nuclei,geometry)) do (n,g)
            n.Z == g.Z && n.center == g.center
        end || throw(ArgumentError("resolved nuclear potential belongs to a different geometry"))
    end
    validate_nuclear_grid(v,grid)
    return v,electronic_configuration(v.nuclei;charge,electron_count)
end

"""
    electronic_structure(system; grid, nuclear_potential, charge, electron_count,
                         initial_orbitals, initial=:gaussian, functional=nothing, extra_potential,
                         sources=(), local_options=(;), kwargs...)

Solve one electron with `eigensolve`, or a positive even occupation with
`rhf` or `dft` when a functional is supplied. Supply a 3D Lobatto grid and a nuclear model or resolved potential.
RHF also accepts `initial=:noninteracting`, using the same seeds for the
initial one-electron solve. `initial_orbitals` overrides the Gaussian block.
`local_options` go to `LocalPotential` and remaining solver controls go to
the selected solver. Static `sources` and `extra_potential` enter only the
electron Hamiltonian.
"""
function electronic_structure(system::AbstractSystem;grid=nothing,nuclear_potential=nothing,charge=nothing,
                              electron_count=nothing,functional=nothing,grid_options=(;),kwargs...)
    require_nuclear_potential(nuclear_potential)
    grid = isolated_grid(system,grid,grid_options)
    v,configuration = isolated_inputs(system,grid,nuclear_potential,charge,electron_count)
    return solve_isolated(v,configuration,grid;functional,kwargs...)
end

"""
    rhf(system::AtomsBase.AbstractSystem; grid, nuclear_potential, kwargs...)

Closed-shell entry point for the same isolated input as `electronic_structure`.
"""
function rhf(system::AbstractSystem;grid=nothing,nuclear_potential=nothing,charge=nothing,
             electron_count=nothing,grid_options=(;),kwargs...)
    require_nuclear_potential(nuclear_potential)
    grid = isolated_grid(system,grid,grid_options)
    v,configuration = isolated_inputs(system,grid,nuclear_potential,charge,electron_count)
    configuration.occupation == 2 ||
        throw(ArgumentError("RHF requires a positive even electron count; use electronic_structure for one electron"))
    return solve_isolated(v,configuration,grid;kwargs...)
end

"""
    dft(system::AtomsBase.AbstractSystem; grid, nuclear_potential, functional, kwargs...)

Solve a positive even electron count on an explicit Lobatto grid. Accepts the
isolated geometry, nuclear model, initial orbitals and external-field controls
of `electronic_structure`. The total includes point nuclear repulsion.
"""
function dft(system::AbstractSystem;grid=nothing,nuclear_potential=nothing,functional,charge=nothing,
             electron_count=nothing,grid_options=(;),kwargs...)
    require_nuclear_potential(nuclear_potential)
    required_functional(functional)
    grid = isolated_grid(system,grid,grid_options)
    v,configuration = isolated_inputs(system,grid,nuclear_potential,charge,electron_count)
    configuration.occupation == 2 ||
        throw(ArgumentError("restricted DFT requires a positive even electron count"))
    return solve_isolated(v,configuration,grid;functional,kwargs...)
end

function isolated_grid(system,grid,options)
    isnothing(grid) && return generate_grid(system;options...)
    isempty(options) || throw(ArgumentError("grid_options apply only when generating a grid"))
    return grid
end

function solve_isolated(v,configuration,grid;initial_orbitals=nothing,initial_states=nothing,
                        initialization=nothing,initial=nothing,
                        extra_potential=nothing,sources=(),local_options=(;),
                        initialization_options=(;),functional=nothing,kwargs...)
    n = configuration.occupied_count
    one_electron = configuration.occupation == 1
    one_electron && !isnothing(functional) &&
        throw(ArgumentError("restricted DFT requires a positive even electron count"))
    preparation = initialization_method(initialization,initial,:direct)
    !(one_electron && preparation === :noninteracting) ||
        throw(ArgumentError("noninteracting initialization requires a closed shell"))
    all(s -> s isa GaussianSource,sources) || throw(ArgumentError("sources must be GaussianSource values"))
    fields = isnothing(extra_potential) ? (v,sources...) : (v,sources...,extra_potential)
    V = LocalPotential(local_fields(fields...);local_options...)
    H = HamiltonOperator(V)
    input = selected_seeds(initial_states,initial_orbitals)
    seeds = isnothing(input) ? gaussian_orbitals(grid,atomic_seed_terms(v.nuclei,n,eltype(grid.weights))) :
            state_block(input)
    length(seeds) == n || throw(ArgumentError("provide $n occupied trial orbitals"))
    check_grid(grid,check_initial_states(seeds))
    solver = if one_electron
        eigensolve(H,seeds;kwargs...)
    else
        scf_with_states(H,seeds,functional;initialization=preparation,initialization_options,kwargs...)
    end
    if solver isa DFTResult
        energy = solver.energy
        nuclear = if isempty(sources) && isnothing(extra_potential)
            energy.external
        else
            attraction = LocalPotential(v;local_options...)
            2sum(s -> real(braket(s,attraction*s)),solver.occupied)
        end
        parts = merge(energy,(; nuclear_attraction=nuclear,additional_external=energy.external-nuclear))
        solver = DFTResult(solver.occupied,solver.energies,parts,solver.converged,solver.status,
                           solver.iterations,solver.history,solver.diagnostics,solver.functional)
    end
    electronic = one_electron ? only(solver.energies) : solver.energy.total
    repulsion = nuclear_repulsion(v)
    return IsolatedResult(solver,configuration,v,electronic,repulsion,electronic+repulsion)
end
