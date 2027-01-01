
density_operator(so::ScalarField) = ScalarField(get_elementgrid(so), so.vals)
density_operator(qs::QuantumState) = ScalarField(get_elementgrid(qs), ketbra(qs, qs))

function density_operator(qs1::QuantumState, qs2::QuantumState)
    return ScalarField(get_elementgrid(qs1), ketbra(qs1, qs2))
end

"""
    electric_potential(cdensity::ScalarField)

Apply the Coulomb kernel to signed charge coefficients. Values are charge per
native coordinate volume, with the charge unit stored on the operator.
Dimensionless input is interpreted in elementary charges. The result expresses
the potential energy of a positive elementary test charge in hartrees.
"""
function electric_potential(cdensity::ScalarField{TA,T,3}; correction=true,
                            tail_correction=get_elementgrid(cdensity).tail_correction) where {TA,T}
    units = unit(cdensity)
    if dimension(cdensity) == dimension(u"C/m^3")
        units *= unit(get_elementgrid(cdensity))^3
    end
    @argcheck dimension(units) == dimension(u"C") || dimension(units) == dimension(1)
    grid = get_elementgrid(cdensity)
    @argcheck dimension(grid) == dimension(u"m")
    values = apply_poisson(grid,cdensity.vals; tail_correction)
    R = typeof(real(zero(eltype(values))))
    charge = dimension(units) == dimension(u"C") ? R(ustrip(u"e_au",one(R)*units)) : one(R)
    length_scale = coulomb_scale(grid,R)
    values .*= charge*length_scale
    return ScalarField(grid,values; unit=u"hartree")
end


##


abstract type AbstractSlaterDeterminant{S<:QuantumState} <: AbstractVector{S} end


"""
    SlaterDeterminant(states)

Hold a spatial orbital block for restricted calculations on a common grid.
"""
struct SlaterDeterminant{S<:QuantumState} <: AbstractSlaterDeterminant{S}
    orbitals::Vector{S}

    function SlaterDeterminant(orbitals::AbstractVector; orthogonalize=true)
        grid = check_initial_states(orbitals)
        T = float(promote_type(eltype(grid.weights),map(s -> eltype(s.psi),orbitals)...))
        u = unit(first(orbitals))
        R = typeof(real(zero(T)))
        states = [QuantumState(grid,T.(s.psi) .* R(ustrip(u,one(R)*unit(s))),u)
                  for s in orbitals]
        if orthogonalize
            orthonormalize!(states)
        else
            normalize!.(states)
            validate_occupied(states,grid)
        end
        new{eltype(states)}(states)
    end

    # Internal constructor for blocks already orthonormalized by the solver.
    SlaterDeterminant(states::Vector{S}, ::Val{:orthonormal}) where {S<:QuantumState} =
        new{S}(states)
end

Base.IndexStyle(::Type{<:SlaterDeterminant}) = IndexLinear()

function SlaterDeterminant(orbitals::QuantumState...)
    return SlaterDeterminant(collect(orbitals))
end 

pointwise_density(sd::SlaterDeterminant) = sum(density_operator,sd.orbitals)

function Base.show(io::IO, ::MIME"text/plain", s::SlaterDeterminant)
    print(io, "SlaterDeterminant $(length(s.orbitals)) orbitals")
end

function Base.show(io::IO, s::SlaterDeterminant)
    print(io, "SlaterDeterminant $(length(s.orbitals)) orbitals")
end

Base.size(sd::SlaterDeterminant) = size(sd.orbitals)

get_elementgrid(sd::SlaterDeterminant) = get_elementgrid(sd.orbitals[1])

Base.getindex(sd::SlaterDeterminant, i) = sd.orbitals[i] 


##

function legacy_coulomb(sd::SlaterDeterminant)
    ρ = pointwise_density(sd)
    ϕ = electric_potential(ρ)
    return LocalPotential(ϕ)
end


function legacy_exchange(sd::SlaterDeterminant, i::Integer)
    @argcheck 0 < i <= length(sd)
    ψ = sum(sd) do ϕ
        ρ = density_operator(ϕ, sd[i])
        tmp = electric_potential(ρ)
        LocalPotential(tmp) * ϕ
    end
    return ψ
end


"""
    fock_matrix(determinant, H)

Evaluate the Fock operator matrix in the supplied occupied orbital block.
"""
function fock_matrix(sd::SlaterDeterminant, H::AbstractHamiltonOperator)
    J = legacy_coulomb(sd)
    F = pmap( axes(sd,1) ) do j
        Kψⱼ = legacy_exchange(sd, j)
        tmp = map( axes(sd,1) ) do i  #TODO Fock matrix is symmetric, thus here is a little extra
            # F = h + 2J - K
            braket(sd[i], H, sd[j]) + 2*braket(sd[i], J, sd[j]) - braket(sd[i], Kψⱼ) 
        end
        tmp
    end
    return reduce(hcat, F)
end


function overlap_matrix(sd::SlaterDeterminant)
    #TODO Make this calculation to use symmetricity of the result
    # Also some kind of parallelization might work here
    S = map( Iterators.product(axes(sd,1), axes(sd,1)) ) do (i,j)
            braket(sd[i], sd[j])
    end
    return S
end



function helmholtz_equation(sd::SlaterDeterminant, H::HamiltonOperator, J::ScalarOperator, i::Integer)
    ψ = sd[i]
    Kψ = legacy_exchange(sd, i)
    E = braket(ψ, H, ψ) + 2*braket(ψ, J, ψ) - braket(ψ, Kψ) |> real
    if E >= 0u"hartree"
        DomainError("Orbital $i has positive energy") |> throw
    end
    k = sqrt(-2H.T.m * E)/u"ħ_au"
    ϕ = (H.V + 2J) * ψ - Kψ  
    ϕ *= H.T.m * 1u"ħ_au^-2"
    tmp = helmholtz_equation(ϕ, k)
    return normalize!(tmp)
end


function helmholtz_equation(sd::SlaterDeterminant, H::AbstractHamiltonOperator)
    J = legacy_coulomb(sd)
    tmp = pmap( axes(sd,1) ) do i
        helmholtz_equation(sd, H, J, i)
    end
    return SlaterDeterminant(tmp)
end


function legacy_scf(sd::SlaterDeterminant, H::AbstractHamiltonOperator; max_iter::Int=10, tol=1E-6)
    @argcheck tol > 0
    @argcheck max_iter > 0
    function _check_overlap(sd0, sd1)
        tmp = (abs ∘ braket).(sd0, sd1) |> minimum
        return round(1 - tmp; sigdigits=2)
    end
    @info "Starting scf with $max_iter maximum iterations and $tol tolerance."
    t = @elapsed begin
        sdn = helmholtz_equation(sd, H)
        dS = _check_overlap(sd, sdn)
        sd = sdn
    end
    @info "i = 1,  ΔS = $dS,  t = $(round(t; digits=1)*u"s")"
    for i in 2:max_iter
        t = @elapsed begin 
            sdn = helmholtz_equation(sd, H)
            dS = _check_overlap(sd, sdn)
            sd = sdn
        end
        @info "i = $i,  ΔS = $dS, t = $(round(t; digits=1)*u"s")"
        if  dS < tol
            @info "Targeted tolerance archieved. Exiting scf. $dS < $tol" 
            break
        end 
    end
    return sd
end


function scf(sd::SlaterDeterminant, H::AbstractHamiltonOperator; max_iter=10, tol=1E-6)
    return legacy_scf(sd,H; max_iter,tol)
end



"""
    hf_energy(determinant, H[, F])

Evaluate the restricted HF electronic energy from the supplied orbital
block. An existing Fock matrix can be supplied for the older operator path.
"""
function hf_energy(sd::SlaterDeterminant, H::AbstractHamiltonOperator, F::AbstractMatrix)
    # The trace is invariant under occupied-space rotations.
    return sum( psi->braket(psi,H,psi), sd ) + sum( diag(F) )
end

function hf_energy(sd::SlaterDeterminant, H::AbstractHamiltonOperator)
    F = fock_matrix(sd, H)
    return hf_energy(sd, H, F)
end
Base.@deprecate scf!(sd::SlaterDeterminant,H::AbstractHamiltonOperator; kwargs...) scf(sd,H; kwargs...)

"""Deprecated alias for the determinant form of `scf`. Returns a new block."""
scf!
