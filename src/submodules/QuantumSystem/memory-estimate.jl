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
    budget = workspace_limit(budget)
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
    partition = memory_partition(persistent+kernels+axes+scratch+xc_bytes,headroom,budget)
    return (; persistent,kernels,axes,scratch,xc=xc_bytes,history,partition...)

end

function memory_partition(working,headroom,budget)
    allowance = ceil(Int,working*headroom)
    total = working + allowance
    if !isnothing(budget) && total > budget
        throw(ArgumentError("estimated numerical storage with headroom is $total bytes, exceeding the experimental budget of $budget bytes"))
    end
    return (; headroom=allowance,total)
end

"""
    estimate_memory(grid; electron_count=2, method=:rhf, orbitals=nothing,
                    budget=nothing, kwargs...)

Estimate logical allocation sizes on a constructed grid. Device estimates keep
coordinate/quadrature descriptions and small solver histories on the host.
Read byte counts such as `estimate.bytes.host` and `estimate.bytes.device`
from the result. `budget` checks the estimate with headroom and does not
limit runtime allocations. Allocator pools, vendor library scratch and
previous retained results are excluded.
"""
function estimate_memory(grid;electron_count=2,method=:rhf,orbitals=nothing,
                         coefficient_type=eltype(grid.weights),max_workspace_bytes=16MiB,
                         headroom=.25,budget=nothing,kwargs...)
    method in (:eigensolve,:rhf,:dft) || throw(ArgumentError("unknown memory estimate method $method"))
    if isnothing(orbitals)
        method === :eigensolve &&
            throw(ArgumentError("provide orbitals (number of eigenstates) for eigensolve"))
        electron_count isa Integer && electron_count > 0 && iseven(electron_count) ||
            throw(ArgumentError("provide a positive even electron count"))
        orbitals = electron_count÷2
    end
    # Without a limit use the baseline assumption and report it explicitly.
    local_bytes = something(workspace_limit(max_workspace_bytes),16MiB)
    e = estimate_execution_bytes(grid;orbitals,coefficient_type,xc=method === :dft,
                                  local_workspace_bytes=local_bytes,headroom,budget=nothing,kwargs...)
    field = length(grid)*sizeof(coefficient_type)
    green = tensor_scratch_count(grid.weights,coefficient_type)*field
    resident = orbitals*field
    host_metadata = sum(r -> length(r)*sizeof(eltype(r)),grid.r) +
        sum(k -> (length(k.nodes)+length(k.weights))*sizeof(eltype(k.nodes)),values(IdDict(k.Tmat => k for k in grid.Ttensor)))
    factors = e.kernels+e.axes+length(grid.weights)*sizeof(eltype(grid.weights))
    solver = method === :eigensolve ? (orbitals+2)*field+local_bytes : e.scratch-green+field
    working = factors+resident+green+solver+e.xc
    allocation = memory_partition(working,headroom,workspace_limit(budget))
    host = host_metadata + e.history + (on_cpu(grid.weights) ? allocation.total : 0)
    device = on_cpu(grid.weights) ? 0 : allocation.total
    parts = (; grid_and_kernels=factors,resident_orbitals=resident,green_scratch=green,
             local_and_solver_scratch=solver,xc_scratch=e.xc,history=e.history,
             host_metadata,headroom=allocation.headroom,host,device,total=host+device)
    return MemoryEstimate(parts,method,orbitals,coefficient_type,local_bytes)
end

struct MemoryEstimate{P,T}
    bytes::P
    method::Symbol
    orbitals::Int
    coefficient_type::Type{T}
    assumed_local_limit::Int64
end

pretty_bytes(b) = b >= MiB ? "$(round(b/MiB; digits=2)) MiB" :
                  b >= 1024 ? "$(round(b/1024; digits=2)) KiB" : "$b bytes"
function Base.show(io::IO,estimate::MemoryEstimate)
    b = estimate.bytes
    print(io,"Memory estimate for ",estimate.method," (",estimate.orbitals," orbitals, ",
          estimate.coefficient_type,"): ",pretty_bytes(b.host)," host, ",pretty_bytes(b.device)," device")
end

function Base.show(io::IO,::MIME"text/plain",estimate::MemoryEstimate)
    show(io,estimate)
    for (name,bytes) in pairs(estimate.bytes)
        print(io,"\n  ",replace(string(name),'_'=>' '),"  ",pretty_bytes(bytes))
    end
    print(io,"\n  Assumed local workspace allowance per workspace  ",pretty_bytes(estimate.assumed_local_limit))
end
