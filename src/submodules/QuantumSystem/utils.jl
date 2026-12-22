
function particle_in_box(ceg, nx::Int, ny::Int, nz::Int)
    @assert nx > 0
    @assert ny > 0
    @assert nz > 0
    r = position_operator(ceg)
    Lx = element_size(ceg, 1)
    Ly = element_size(ceg, 2)
    Lz = element_size(ceg, 3)
    T = (eltype∘eltype)(ceg)
    kx = T( nx * (π/Lx) )
    ky = T( ny * (π/Ly) )
    kz = T( nz * (π/Lz) )
    tmp = sin( kx*(r[1] + T(Lx/2)) ) *
            sin( ky*(r[2] + T(Ly/2)) ) * sin( kz*(r[3] + T(Lz/2)) )
    psi = QuantumState(ceg, tmp.vals)
    return normalize!(psi)
end


"""
    helmholtz_equation(source::QuantumState, k)

Apply the positive Yukawa kernel to a source. The result has units of source
times length squared. Supply `k` in native inverse length or with explicit units.
"""
function helmholtz_equation(qs::QuantumState, k; tail_correction=get_elementgrid(qs).tail_correction)
    grid = get_elementgrid(qs)
    return QuantumState(grid, apply_helmholtz(grid, qs.psi, k; tail_correction), unit(qs)*unit(grid)^2)
end


function helmholtz_equation(qs::QuantumState, H::HamiltonOperator)
    source = LinearAlgebra.normalize(qs)
    energy = real(braket(source,H,source))
    energy < zero(energy) ||
        throw(ArgumentError("the single-energy Helmholtz update requires negative energy; use eigensolve for fixed-shift preconditioning"))
    grid = get_elementgrid(source)
    potential = uconvert(u"hartree",potential_operator(H.V)*source)
    R = typeof(real(zero(eltype(potential.psi))))
    a = kinetic_scale(H.T,grid,u"hartree",R)
    k = sqrt(-R(ustrip(u"hartree",energy))/a)
    values = apply_helmholtz(grid,potential.psi,k)
    values ./= -R(4)*R(pi)*a
    return normalize!(QuantumState(grid,values))
end


function scf(qs::QuantumState, H::HamiltonOperator; max_iter=10, conv=1e-6)
    E₀ = braket(qs, H, qs)
    @info "Initial energy is $E₀"
    tmp = helmholtz_equation(qs, H)
    E = braket(tmp, H, tmp)
    rchange = round( (E-E₀)/E₀ |> abs; sigdigits=2)
    @info "i=1 Energy is $E  :  relative change is $rchange"
    if rchange > conv
        for i in 2:max_iter
            E₀ = E
            tmp = helmholtz_equation(tmp, H)
            E = braket(tmp, H, tmp)
            rchange = round( (E-E₀)/E₀ |> abs; sigdigits=2)
            @info "i=$i Energy is $E  :  relative change is $rchange"
            if rchange < conv
                break
            end
        end
    end
    return tmp
end


"""
    nuclear_potential_harrison_approximation(args; kwargs)

Calculates Harrison style nuclear potential.
See [J. Chem. Phys. 121, 11587 (2004)](https://doi.org/10.1063/1.1791051)
for reference.

# Args
- `ceg`                       : Element grid used in calculation
- `system`                    : AtomsBase system

# Kwargs
- `electron_charge=-1u"e_au"`   : Electron charge in further calculations
- `precision=1E-6`              : Desired precision
"""
function nuclear_potential_harrison_approximation(
    ega,
    system;
    electron_charge=-1u"e_au",
    precision=1E-6
)
    r_op = position_operator(ega)
    V = sum( 1:length(system) ) do i 
        Zᵢ = atomic_number(system, i)
        rᵢ = position(system, i)
        # Harrison's special term for scaling the potential
        # to desired accuracy
        c_param = cbrt( 0.00435 * precision / Zᵢ^5 )

        rr = r_op - rᵢ
        # These two dont have unit
        r² = ( rr ⋅ rr ) / (c_param*u"bohr")^2 |> auconvert  
        r  = sqrt(r²) + 1E-10  # Make sure that no zero division

        U = erf(r)/r + 1/(3*√π) * ( exp(-r²) + 16exp(-4r²) )
        -1u"hartree" / c_param * (Zᵢ * austrip(electron_charge) ) * U
    end
    return V
end


function gaussian_state(ega, r, alpha)
    pos = position_operator(ega)
    r_tmp = pos - r
    tmp = exp(alpha * (r_tmp ⋅ r_tmp) )
    ψ = QuantumState(tmp)
    normalize!(ψ)
    return ψ
end