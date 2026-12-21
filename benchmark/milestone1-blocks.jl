# julia --project -t4 benchmark/milestone1-blocks.jl [output_dir]
using HKQM.HelmholtzKernel
using LinearAlgebra, Unitful, CSV
include(joinpath(@__DIR__,"..","test","kernel-reference.jl"))

outdir = isempty(ARGS) ? mktempdir(;cleanup=false) : mkpath(first(ARGS))
const GK = HelmholtzKernel
rows = NamedTuple[]
leg = ElementGridLegendre(-0.2,0.6,3)
lob = ElementGridLobatto(0.1,1.3,4)
for (label,x,y,t) in (("small_t",leg,lob,1e-6), ("overlap",leg,lob,1.7),
                       ("touch",leg,ElementGridLobatto(0.6,1.1,3),18.),
                       ("separated",leg,ElementGridLegendre(1.,1.7,2),1.2),
                       ("order32",ElementGridLobatto(2.0^30,2.0^30+0.5,32),
                                  ElementGridLobatto(2.0^30,2.0^30+0.5,32),90.))
    entries = label == "order32" ? [CartesianIndex(1,1),CartesianIndex(7,9),
                                    CartesianIndex(16,16),CartesianIndex(31,32)] :
              collect(CartesianIndices((length(x),length(y))))
    reference = [reference_entry(x,y,t,Tuple(I)...) for I in entries]
    refined = [reference_entry(x,y,t,Tuple(I)...;rtol=big"1e-19") for I in entries]
    for bits in (128,256,512)
        elapsed = @elapsed K = GK.evaluate_K_block(x,y,t;precision=bits)
        e = K[entries] .- refined
        row = (; label, degree_x=length(x)-1, degree_y=length(y)-1,
                bounds_x=string(element_bounds(x)),bounds_y=string(element_bounds(y)),
                t,bits,tested_entries=length(entries),seconds=elapsed,
                max_absolute_error=Float64(maximum(abs,e)), norm_relative_error=Float64(norm(e)/norm(refined)),
                reference_max_change=Float64(maximum(abs,reference-refined)))
        push!(rows,row)
        println(row)
    end
end
CSV.write(joinpath(outdir,"blocks.csv"),rows)
