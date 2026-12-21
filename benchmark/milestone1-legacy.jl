# julia --project -t4 benchmark/milestone1-legacy.jl [output_dir]
import HKQM
using HKQM.HelmholtzKernel
using HKQM.QuantumSystem
using LinearAlgebra, Statistics, CSV
using Unitful, UnitfulAtomic

outdir = isempty(ARGS) ? mktempdir(;cleanup=false) : mkpath(first(ARGS))
BLAS.set_num_threads(1)
bounds = (0.,0.125,0.5,2.,8.,32.,128.,512.,2048.,8192.)
counts = (20,18,18,16,12,10,10,10,10)

function compare_legacy!(rows,bounds,counts)
    N, ne = 16, 4
    q = AuxiliaryGrid(Float64,bounds,counts)
    axis = ElementGridVectorLegendre(ElementVector(-6.,-3.,0.,3.,6.),N)
    grid = ElementGridArray(axis,axis,axis;tgrid=q)
    oldgrid = HKQM.CubicElementGrid(12u"bohr",ne,N)
    @assert vec(HKQM.grid1d(oldgrid)) ≈ collect(axis) rtol=2e-15
    old_layout(a) = permutedims(reshape(a,N,ne,N,ne,N,ne),(1,3,5,2,4,6))
    new_layout(a) = reshape(permutedims(a,(1,4,2,5,3,6)),size(grid))
    for k in (0.,1.)
        parts = [HKQM.HelmholtzTensorLinear(oldgrid,n;tmin=bounds[i],tmax=bounds[i+1],k)
                 for (i,n) in pairs(counts)]
        tensor = HKQM.HelmholtzTensorCombination(parts...)
        @assert tensor.t ≈ q.nodes rtol=2e-15
        @assert tensor.wt ≈ q.weights .* exp.(-abs2.(k./(2 .* q.nodes))) rtol=2e-15
        p = iszero(k) ? poisson_accuracy(grid;arrays=true) : helmholtz_accuracy(grid;k,arrays=true)
        source = old_layout(p.data.source)
        # The legacy implementation performs a source-quadrature collocation
        # directly at nodal destinations. Cache the legacy 5D tensor once.
        apply_old() = new_layout(HKQM.poisson_equation(source,tensor;correction=false))
        stock = apply_old()
        coefficients = HKQM.give_whole_tensor(Float64,tensor)
        reshape(permutedims(coefficients,(1,3,2,4,5)),N*ne,N*ne,:)
        cached_setup = @elapsed begin
            coefficients = HKQM.give_whole_tensor(Float64,tensor)
            cached = reshape(permutedims(coefficients,(1,3,2,4,5)),N*ne,N*ne,:)
        end
        tmp1,tmp2 = similar(p.data.source),similar(p.data.source)
        function apply_cached()
            result = zeros(size(grid))
            for t in eachindex(tensor.wt)
                K = @view cached[:,:,t]
                result .+= HKQM.poisson_equation!(tmp1,tmp2,p.data.source,K,K,K,tensor.wt[t])
            end
            return result
        end
        # The stock reducer reuses an array returned by each term. An independent
        # accumulator keeps every contribution, including the first terms of each
        # reduction block, and gives the intended legacy collocation result.
        old = apply_cached()
        apply_new() = iszero(k) ? apply_poisson(grid,p.data.source) :
                                 apply_helmholtz(grid,p.data.source,k)
        weights = get_weight(grid)
        rel(error) = sqrt(sum(weights .* abs2.(error))/sum(weights .* abs2.(p.data.reference)))
        error = old-p.data.reference
        row = (; k, equation=iszero(k) ? "Poisson" : "Helmholtz", spatial_nodes=N,
                elements=ne, auxiliary_points=length(q.nodes), cutoff=last(bounds),
                old_max=maximum(abs,error), old_rel_l2=rel(error),
                old_stock_max=maximum(abs,stock-p.data.reference),
                old_stock_delta=maximum(abs,stock-old),
                old_overlap_error=abs(sum(weights .* old .* p.data.source)-p.metrics.integrated_reference),
                new_max=p.metrics.max_absolute_error, new_rel_l2=p.metrics.relative_l2_error,
                new_overlap_error=p.metrics.integrated_error,
                old_package_seconds=median([@elapsed apply_old() for _ in 1:3]),
                old_cached_seconds=median([@elapsed apply_cached() for _ in 1:3]),
                new_cached_seconds=median([@elapsed apply_new() for _ in 1:3]),
                old_cache_setup_seconds=cached_setup, old_cache_bytes=Base.summarysize(cached))
        push!(rows,row)
        println(row)
    end
end

rows = NamedTuple[]
compare_legacy!(rows,bounds[1:5],counts[1:4])
compare_legacy!(rows,bounds,counts)
CSV.write(joinpath(outdir,"legacy.csv"),rows)
