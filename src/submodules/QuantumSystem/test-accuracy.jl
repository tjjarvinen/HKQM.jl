native_parameter(x, u) = x
native_parameter(x::Unitful.AbstractQuantity, u) = ustrip(u, x)

struct GreenAccuracy{M,G,D}
    metrics::M
    metadata::G
    data::D
end

function Base.show(io::IO, result::GreenAccuracy)
    m, grid = result.metrics, result.metadata
    equation = isnothing(grid.k) ? "Poisson" : "Helmholtz"
    print(io,equation," accuracy on ",grid.size," (",grid.mass_matrix,")",
          ", max error ",m.max_absolute_error," ",grid.field_unit,
          ", relative L2 ",m.relative_l2_error,", integrated error ",m.integrated_error)
end

"""
    poisson_accuracy(grid; alpha=1, center=(0,0,0), source_type, arrays=false,
                     mass_matrix=grid.mass_matrix, tail_correction=grid.tail_correction)

Compare the nodal potential of a unit Gaussian charge against its full-space
Coulomb potential. Alpha is in native inverse length squared, and center in
native length. Unitful parameters are also accepted. Absolute potential errors
and the Coulomb integral use native inverse length. Read
`result.metrics.max_absolute_error`, `result.metrics.relative_l2_error`
and `result.metadata.field_unit` for reporting. Set `arrays=true` to return
the sampled source, numerical solution and reference.
"""
function poisson_accuracy(grid; alpha=1, center=(0,0,0),
                          source_type=eltype(grid.weights), arrays=false,
                          mass_matrix=grid.mass_matrix, tail_correction=grid.tail_correction)
    return gaussian_accuracy(grid,alpha,center,nothing,source_type,arrays,mass_matrix,tail_correction)
end

"""
    helmholtz_accuracy(grid; alpha=1, center=(0,0,0), k=1, source_type,
                       arrays=false, mass_matrix=grid.mass_matrix, tail_correction=grid.tail_correction)

Compare the nodal Yukawa solution against a manufactured dimensionless Gaussian.
Alpha and center follow [`poisson_accuracy`](@ref). k is in native inverse length
or can be supplied with units. k=0 tests the manufactured Poisson case.
The result has the same error metrics and metadata as `poisson_accuracy`.
"""
function helmholtz_accuracy(grid; alpha=1, center=(0,0,0), k=1,
                             source_type=eltype(grid.weights), arrays=false,
                             mass_matrix=grid.mass_matrix, tail_correction=grid.tail_correction)
    return gaussian_accuracy(grid,alpha,center,k,source_type,arrays,mass_matrix,tail_correction)
end

function gaussian_sample(r2, a, ::Nothing)
    return (a/typeof(a)(pi))^oftype(a,1.5) * exp(-a*r2)
end

function gaussian_sample(r2,a,k)
    return ((6a-4a^2*r2+k^2)/(4*typeof(a)(pi))) * exp(-a*r2)
end

function gaussian_reference(r2,a,::Nothing)
    return iszero(r2) ? 2sqrt(a/typeof(a)(pi)) : erf(sqrt(a*r2))/sqrt(r2)
end

gaussian_reference(r2,a,k) = exp(-a*r2)

gaussian_overlap(a,::Nothing) = sqrt(2a/typeof(a)(pi))
gaussian_overlap(a,k) = (3a+k^2)/(4*typeof(a)(pi)) * (typeof(a)(pi)/(2a))^oftype(a,1.5)

function gaussian_accuracy(grid, alpha, center, k, ::Type{S}, arrays, mass_matrix, tail_correction) where S
    u = unit(grid)
    R = typeof(real(zero(S)))
    a = R(native_parameter(alpha,u^-2))
    c = map(x -> R(native_parameter(x,u)),Tuple(center))
    κ = isnothing(k) ? nothing : native_parameter(k,u^-1)
    κ isa Integer && (κ = R(κ))
    C = isnothing(κ) ? R : promote_type(R,typeof(κ))
    length(c) == 3 && all(isfinite,c) || throw(ArgumentError("provide three finite center coordinates"))
    isfinite(a) && a > 0 || throw(ArgumentError("alpha must be finite and positive"))

    distances(I, ::Type{T}) where T =
        sum(i -> abs2(T(grid.r[i][I[i]])-T(c[i])),1:3)
    source = [S(gaussian_sample(distances(I,C),C(a),isnothing(κ) ? nothing : C(κ)))
              for I in CartesianIndices(size(grid))]
    source = on_storage(grid.weights,source)
    elapsed = @elapsed begin
        numerical = isnothing(κ) ? apply_poisson(grid,source; mass_matrix, tail_correction) :
                                    apply_helmholtz(grid,source,κ; mass_matrix, tail_correction)
        synchronize(get_backend(numerical))
    end
    Q = promote_type(Float64,R,typeof(real(zero(eltype(numerical)))))
    aq = Q(a)
    kq = isnothing(κ) ? nothing : Q(κ)
    reference = [gaussian_reference(distances(I,Q),aq,kq) for I in CartesianIndices(size(grid))]
    reference = on_storage(grid.weights,reference)
    error = abs.(numerical .- reference)
    max_error, location = findmax(error)
    weights = get_weight(grid)
    l2(x) = sqrt(sum(weights .* abs2.(x)))
    refnorm = l2(reference)
    errornorm = l2(error)
    integrated = sum(weights .* conj.(source) .* numerical)
    integrated_ref = gaussian_overlap(aq,kq)
    quadrature = first(grid.Ttensor)
    metadata = (; size=size(grid), basis=map(g -> nameof(typeof(g)),Tuple(grid.elements)),
                element_bounds=map(g -> element_bounds.(g.elements),Tuple(grid.elements)),
                element_nodes=map(g -> length.(g.elements),Tuple(grid.elements)),
                mass_matrix, tail_correction, auxiliary_nodes=copy(quadrature.nodes),
                auxiliary_weights=copy(quadrature.weights),
                auxiliary_bounds=isnothing(grid.auxiliary_bounds) ? nothing : copy(grid.auxiliary_bounds),
                auxiliary_counts=isnothing(grid.auxiliary_counts) ? nothing : copy(grid.auxiliary_counts),
                alpha=a, center=c, k=κ,
                length_unit=u, source_unit=isnothing(κ) ? u^-3 : u^-2,
                field_unit=isnothing(κ) ? u^-1 : NoUnits,
                overlap_unit=isnothing(κ) ? u^-1 : u,
                grid_type=eltype(weights), source_type=S, calculation_type=eltype(numerical),
                kernel_type=eltype(quadrature.Tmat), construction_precision=grid.construction_precision)
    metrics = (; max_absolute_error=max_error, max_error_location=Tuple(grid[Tuple(location)...]),
               weighted_rms_error=errornorm/sqrt(sum(weights)),
               relative_l2_error=iszero(refnorm) ? nothing : errornorm/refnorm,
               error_l2=errornorm, numerical_l2=l2(numerical), reference_l2=refnorm,
               integrated_value=integrated, integrated_reference=integrated_ref,
               integrated_error=abs(integrated-integrated_ref), application_seconds=elapsed)
    data = arrays ? (; source,numerical,reference) : nothing
    return GreenAccuracy(metrics,metadata,data)
end

# The old exploratory helper accepted the wavefunction exponent and printed the
# signed charge overlap in hartrees. Keep that calling convention for scripts.
function accuracy_test(grid, alpha)
    Base.depwarn("Use poisson_accuracy(grid; alpha=2alpha) for the Gaussian density diagnostic.",
                 :accuracy_test)
    p = poisson_accuracy(grid;alpha=2alpha)
    scale = ustrip(unit(grid),1.0u"bohr")
    calculated = -scale*p.metrics.integrated_value
    reference = -scale*p.metrics.integrated_reference
    println((; calculated,reference,difference=calculated-reference))
    return calculated
end
