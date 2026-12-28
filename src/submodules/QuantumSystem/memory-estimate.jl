"""
    estimate_execution_bytes(grid; orbitals=1, coefficient_type=eltype(grid.weights),
                             xc=false, xc_quadrature=nothing, xc_batch_size=1,
                             local_workspace_bytes=16*1024^2, maxiter=200,
                             headroom=0.25, budget=nothing)

Experimental logical allocation estimate for a restricted calculation on a
constructed grid. Includes conservative allowances for local workspaces,
outer and inner orbital blocks, and one frozen XC field set. History and
projected matrices are host allocations. This estimate excludes driver and
allocator pools, retained prior operators, and vendor library scratch.
"""
function estimate_execution_bytes(grid;orbitals::Int=1,coefficient_type=eltype(grid.weights),
                                  xc::Bool=false,xc_quadrature=nothing,xc_batch_size::Int=1,
                                  local_workspace_bytes::Int=16*1024^2,maxiter::Int=200,
                                  headroom=0.25,budget=nothing)
    orbitals > 0 && maxiter >= 0 && xc_batch_size > 0 && local_workspace_bytes >= 0 &&
        isfinite(headroom) && headroom >= 0 ||
        throw(ArgumentError("invalid orbital, batch, workspace, iteration or headroom estimate"))
    T = coefficient_type
    R = typeof(real(zero(T)))
    field_bytes = length(grid)*sizeof(T)
    seen = IdDict()
    function bytes(array)
        isnothing(array) && return 0
        haskey(seen,array) && return 0
        seen[array] = nothing
        return length(array)*sizeof(eltype(array))
    end
    kernels = sum(k -> bytes(k.Tmat),grid.Ttensor)
    axes = sum(bytes,grid.derivatives) + sum(bytes,grid.axis_weights) +
           sum(bytes,grid.stiffness) + sum(bytes,grid.exact_mass)
    if !isnothing(grid.mass_factors)
        axes += sum(grid.mass_factors) do factor
            bytes(factor isa AbstractVector ? factor :
                  hasproperty(factor,:upper) ? factor.upper : factor.factors)
        end
    end
    persistent = bytes(grid.weights) + (orbitals+1)*field_bytes
    scratch = (4orbitals+18)*field_bytes + 2local_workspace_bytes
    xc_bytes = 0
    if xc
        counts = potential_counts(local_potential(identity,HARTREE;quadrature=xc_quadrature))
        spatial = map(Tuple(grid.elements),counts) do axis,count
            map(e -> isnothing(count) ? cld(3(length(e)-1)+1,2) : count,axis.elements)
        end
        samples = prod(sum,spatial)
        batch = min(xc_batch_size,prod(length,spatial))*prod(maximum,spatial)
        xc_bytes = 4samples*sizeof(R) + batch*(8sizeof(T)+16sizeof(Float64))
    end
    history = maxiter*(320+4orbitals*sizeof(R)) + 8orbitals^2*sizeof(T)
    working = persistent + kernels + axes + scratch + xc_bytes
    allowance = ceil(Int,working*headroom)
    total = working + allowance
    if !isnothing(budget) && total > budget
        throw(ArgumentError("estimated numerical storage with headroom is $total bytes, exceeding the experimental budget of $budget bytes"))
    end
    return (; persistent,kernels,axes,scratch,xc=xc_bytes,history,headroom=allowance,total)
end
