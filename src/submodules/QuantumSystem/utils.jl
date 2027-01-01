
"""
    particle_in_box(grid, nx, ny, nz)

Sample and metric-normalize the product of sine modes in the grid box.
Mode numbers are positive integers.
"""
function particle_in_box(ceg, nx::Int, ny::Int, nz::Int)
    @assert nx > 0
    @assert ny > 0
    @assert nz > 0
    u = unit(ceg)
    low = ntuple(i -> ustrip(u,first(element_bounds(ceg,i))),3)
    widths = ntuple(i -> ustrip(u,element_size(ceg,i)),3)
    R = eltype(ceg.weights)
    k = R(pi) .* (nx,ny,nz) ./ widths
    return normalize!(QuantumState(ceg,(x,y,z) -> prod(sin.(k .* ((x,y,z) .- low)))))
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


"""
    scf(state, H; max_iter=10, conv=1e-6)
    scf(determinant, H; max_iter=10, tol=1e-6)

Run the older integral iteration and return updated orbitals. Use
`eigensolve` or `rhf` for structured convergence diagnostics.
"""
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


function gaussian_state(ega, r, alpha)
    u = unit(ega)
    center = map(x -> x isa Unitful.Length ? ustrip(u,x) : x,r)
    decay = alpha isa Unitful.AbstractQuantity ? ustrip(u^-2,alpha) : alpha
    return normalize!(QuantumState(ega,(x,y,z) -> exp(decay*sum(abs2,(x,y,z) .- center))))
end
