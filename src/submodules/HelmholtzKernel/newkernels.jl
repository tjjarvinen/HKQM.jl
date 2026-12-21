"""
    FPrimitive{T}

Stores Fₖ function parameters:

- Polynomian coeffs for poly * Gaussian
- Constant for const
"""
struct FPrimitive{T}
    t::T
    gaussian_poly::Vector{T}
    erf_coeff::T
end


@inline function evaluate(F::FPrimitive{T}, x) where T
    xT = T(x)
    tx = F.t * xT
    erf_part = F.erf_coeff * erf(tx)

    if isempty(F.gaussian_poly) # we have F₀
        return erf_part
    else                        # Fᵢ i>0
        return evalpoly(xT, F.gaussian_poly) * exp(-(tx * tx)) + erf_part
    end
end


function build_F_primitives(maxk::Int, t::T) where {T}
    @assert maxk ≥ 0
    F = Vector{FPrimitive{T}}(undef, maxk + 1)

    F[1] = FPrimitive{T}(t, T[], sqrt(T(pi)) / (2t))          # F_0
    maxk == 0 && return F
    F[2] = FPrimitive{T}(t, T[-one(T)/(2t^2)], zero(T))       # F_1

    for k in 2:maxk
        scale = T(k - 1) / (2t^2)

        old = F[k-1]  # F_{k-2}, because Julia index k-1 corresponds to degree k-2

        poly = zeros(T, k)  # powers 0 through k-1

        for i in eachindex(old.gaussian_poly)
            poly[i] += scale * old.gaussian_poly[i]
        end

        poly[k] += -one(T) / (2t^2)  # z^(k-1)

        erf_coeff = scale * old.erf_coeff

        F[k+1] = FPrimitive{T}(t, poly, erf_coeff)
    end

    return F
end


@inline function evaluate_H(r::Int, F_next::FPrimitive{T}, z) where T
    r1 = T(r + 1)
    t = F_next.t
    zT = T(z)
    tz = t * zT

    return (zT^(r + 1) / r1) * erf(tz) -
           (2 * t / (sqrt(T(pi)) * r1)) * evaluate(F_next, zT)
end

function evaluate_E_all(s, c, d, Fs::Vector{FPrimitive{T}}) where T
    maxn = length(Fs) - 2
    Es = Vector{T}(undef, maxn + 1)

    sT = T(s)
    cT = T(c)
    dT = T(d)

    differences = [evaluate_H(r, Fs[r+2], sT-cT) -
                   evaluate_H(r, Fs[r+2], sT-dT) for r in 0:maxn]
    powers = [sT^n for n in 0:maxn]

    @inbounds for n in 0:maxn
        total = zero(T)

        for r in 0:n
            coeff = T(binomial_exact(n, r)) * powers[n-r+1]

            if isodd(r)
                coeff = -coeff
            end

            total += coeff * differences[r+1]
        end

        Es[n+1] = total
    end

    return Es
end


function evaluate_G_all(s, c, d, Fs::Vector{FPrimitive{T}}) where T
    maxF = length(Fs) - 1  # Fs[1] = F₀, Fs[maxF+1] = F_maxF

    Gs = zeros(T, maxF + 1, maxF + 1)

    sT = T(s)
    cT = T(c)
    dT = T(d)

    zc = sT - cT
    zd = sT - dT

    # ΔF[ℓ+1] = F_ℓ(s-c) - F_ℓ(s-d)
    ΔF = Vector{T}(undef, maxF + 1)

    @inbounds for ℓ in 0:maxF
        ΔF[ℓ + 1] = evaluate(Fs[ℓ + 1], zc) -
                    evaluate(Fs[ℓ + 1], zd)
    end

    powers = [sT^n for n in 0:maxF]
    @inbounds for n in 0:maxF
        coeffs = [T(binomial_exact(n, r)) * powers[n-r+1] * (isodd(r) ? -1 : 1)
                  for r in 0:n]
        for m in 0:maxF-n
            total = zero(T)
            for r in 0:n
                total += coeffs[r+1] * ΔF[m+r+1]
            end
            Gs[n+1, m+1] = total
        end
    end

    return Gs
end


function evaluate_I_all(
    Px::Int,
    Qy::Int,
    a,
    b,
    c,
    d,
    Fs::Vector{FPrimitive{T}},
) where T
    @assert Px ≥ 0
    @assert Qy ≥ 0

    # Need F up to F_{Px+Qy+1}
    @assert length(Fs) >= Px + Qy + 2

    aT = T(a)
    bT = T(b)
    cT = T(c)
    dT = T(d)

    Es_a = evaluate_E_all(aT, cT, dT, Fs)
    Es_b = evaluate_E_all(bT, cT, dT, Fs)

    Gs_a = evaluate_G_all(aT, cT, dT, Fs)
    Gs_b = evaluate_G_all(bT, cT, dT, Fs)

    maxdegree = Px + Qy
    differences = [[integrate_shifted_F_from_tables(n, k, Fs, Es_b, Gs_b) -
                    integrate_shifted_F_from_tables(n, k, Fs, Es_a, Gs_a)
                    for n in 0:maxdegree-k] for k in 0:Px]

    Is = Matrix{T}(undef, Px + 1, Qy + 1)
    @inbounds for p in 0:Px, q in 0:Qy
        total = zero(T)
        for k in 0:p
            n = p + q - k
            total += T(binomial_exact(p, k)) * differences[k+1][n+1]
        end
        Is[p+1, q+1] = total
    end

    return Is
end

@inline function integrate_shifted_F_from_tables(
    n::Int,
    k::Int,
    Fs::Vector{FPrimitive{T}},
    Es::Vector{T},
    Gs::Matrix{T},
) where T
    Fk = Fs[k + 1]   # Fs[1] == F₀

    total = zero(T)

    # Gaussian polynomial part
    @inbounds for j in eachindex(Fk.gaussian_poly)
        m = j - 1
        total += Fk.gaussian_poly[j] * Gs[n + 1, m + 1]
    end

    # erf part
    if Fk.erf_coeff != zero(T)
        total += Fk.erf_coeff * Es[n + 1]
    end

    return total
end



binomial_exact(n, k) = n <= 66 ? binomial(n, k) : binomial(big(n), k)

const ElementGridVector1D = Union{ElementGridVectorLegendre,ElementGridVectorLobatto}
const ElementGrid1D = Union{ElementGridLegendre,ElementGridLobatto}
const KERNEL_PRECISION_LOCK = ReentrantLock()

function with_kernel_precision(f, bits)
    bits >= 32 || throw(ArgumentError("construction precision must be at least 32 bits"))
    lock(KERNEL_PRECISION_LOCK) do
        setprecision(f, BigFloat, bits)
    end
end

function local_coefficients(eg)
    ξ = BigFloat.(eg.basis.nodes)
    V = [x^p for x in ξ, p in 0:length(ξ)-1]
    return Matrix(transpose(V \ Matrix{BigFloat}(I, length(ξ), length(ξ))))
end

# One common affine coordinate per pair keeps the primitive arguments bounded
# and makes absolute translations irrelevant to the polynomial expansion.
function pair_bounds(x, y)
    a, b = BigFloat.(ustrip.(element_bounds(x)))
    c, d = BigFloat.(ustrip.(element_bounds(y)))
    low, high = min(a,c), max(b,d)
    scale = (high-low)/2
    normalize(z) = (z-low)/scale - 1
    return (normalize(a), normalize(b), normalize(c), normalize(d)), scale
end

function pair_coefficients(local_coeffs, a, b)
    halfwidth = (b-a)/2
    shift = (b+a)/2
    n = size(local_coeffs, 2)
    transform = [r <= p ? binomial_exact(p,r) * (-shift)^(p-r) / halfwidth^p :
                 zero(BigFloat) for p in 0:n-1, r in 0:n-1]
    return local_coeffs * transform
end

function kernel_pair(x, y, cx, cy)
    bounds, scale = pair_bounds(x, y)
    a, b, c, d = bounds
    return (; bounds, scale, cx=pair_coefficients(cx,a,b), cy=pair_coefficients(cy,c,d),
            wx=polynomial_integrals(cx) .* ((b-a)/2*scale),
            wy=polynomial_integrals(cy) .* ((d-c)/2*scale))
end

function polynomial_integrals(coeffs)
    return coeffs * [iseven(p) ? BigFloat(2)/(p+1) : zero(BigFloat)
                     for p in 0:size(coeffs, 2)-1]
end

function kernel_block(pair, t, bits)
    scaled_t = BigFloat(t)*pair.scale
    if 2*scaled_t <= ldexp(one(BigFloat),-cld(bits,2))
        return pair.wx * transpose(pair.wy)
    end
    px, py = size(pair.cx, 2)-1, size(pair.cy, 2)-1
    fs = build_F_primitives(px+py+1, scaled_t)
    moments = evaluate_I_all(px, py, pair.bounds..., fs)
    return (pair.cx * moments * transpose(pair.cy)) .* pair.scale^2
end

# Protect the requested precision against inverse powers of small t in the
# primitive recurrence and amplification from changing polynomial coordinates.
function working_precision(x, y, t, bits)
    isfinite(t) && t >= 0 || throw(ArgumentError("t must be finite and nonnegative"))
    px, py = length(x)-1, length(y)-1
    # The power-basis changes and primitive sums both amplify rounding with
    # increasing degree. Reserve 64 bits beyond the degree-dependent budget
    # for real storage. A larger user-selected precision remains available.
    base = max(bits,32*cld(64+3*(px+py),32))
    iszero(t) && return base
    a, b = BigFloat.(ustrip.(element_bounds(x)))
    c, d = BigFloat.(ustrip.(element_bounds(y)))
    span = exponent(max(b,d)-min(a,c))
    wx, wy = exponent(b-a), exponent(d-c)
    small_t = max(0, -exponent(float(t))-span)
    small_t >= cld(bits,2)+2 && return base
    cancellation = (px+py+3)*small_t +
                   px*max(0,span-wx-1) + py*max(0,span-wy-1)
    # Bucket the guard bits so repeated t points can share shifted coefficients.
    return base + 32*cld(cancellation,32)
end

store_kernel(T, K, bits) = T.(K)
store_kernel(::Type{BigFloat}, K, bits) = map(x -> BigFloat(x; precision=bits), K)

function evaluate_K_block(x::ElementGrid1D, y::ElementGrid1D, t;
                          precision::Int=256, return_type=Float64)
    unit(x) == unit(y) || throw(ArgumentError("spatial elements must use the same units"))
    precision >= 32 || throw(ArgumentError("construction precision must be at least 32 bits"))
    bits = working_precision(x, y, t, precision)
    return with_kernel_precision(bits) do
        pair = kernel_pair(x, y, local_coefficients(x), local_coefficients(y))
        store_kernel(return_type, kernel_block(pair,t,precision), precision)
    end
end

function element_ranges(grid::ElementGridVector1D)
    start = 1
    overlap = grid isa ElementGridVectorLobatto ? 1 : 0
    return map(grid.elements) do elem
        inds = start:start+length(elem)-1
        start = last(inds)+1-overlap
        inds
    end
end

function kernel_pairs(x, y)
    symmetric = x === y
    cx = local_coefficients.(x.elements)
    cy = symmetric ? cx : local_coefficients.(y.elements)
    gx, gy = element_ranges(x), element_ranges(y)
    return [(; pair=kernel_pair(x.elements[i], y.elements[j], cx[i], cy[j]),
              rows=gx[i], cols=gy[j], mirror=symmetric && i != j)
            for i in eachindex(cx) for j in (symmetric ? i : 1):length(cy)]
end

function assemble_kernel(pairs, t, nx, ny, bits)
    K = zeros(BigFloat, nx, ny)
    for (; pair, rows, cols, mirror) in pairs
        block = kernel_block(pair,t,bits)
        @views K[rows, cols] .+= block
        if mirror
            @views K[cols, rows] .+= transpose(block)
        end
    end
    return K
end

function evaluate_K_matrix(x::ElementGridVector1D, y::ElementGridVector1D, t;
                           precision::Int=256, return_type=Float64)
    unit(x) == unit(y) || throw(ArgumentError("spatial grids must use the same units"))
    precision >= 32 || throw(ArgumentError("construction precision must be at least 32 bits"))
    bits = maximum(working_precision(a,b,t,precision) for a in x.elements for b in y.elements)
    return with_kernel_precision(bits) do
        K = assemble_kernel(kernel_pairs(x,y),t,length(x),length(y),precision)
        store_kernel(return_type,K,precision)
    end
end
