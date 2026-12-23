include("milestone4.jl")

function milestone5_cases(preset)
    job(case,functional;xc_q=case.q) = (; case,functional,xc_q)
    he = m4_case("he","He",:gygi,2.,M4_HE)
    h2 = m4_case("h2","H2",:harrison,.4,M4_MOL;shift=-.8)
    if preset == "core"
        return [job(merge(case,(; id="$(case.id)-$f")),f) for case in (he,h2)
                for f in (:lda,:pbe,:pbe0,:b3lyp,:kt2)]
    elseif preset == "refinement"
        n5 = [(merge(case,(; id="$(case.id)-pbe-q12")),12) for case in (he,h2)]
        n6 = [(merge(case,(; id="$(case.id)-pbe-n6",n=6)),12) for case in (he,h2)]
        he_damped = merge(he,(; id="he-pbe-n6-damped",n=6,damping=.24,maxiter=240))
        return [job(case,:pbe;xc_q=q) for (case,q) in vcat(n5,n6,[(he_damped,12)])]
    elseif preset == "options"
        return [
            job(merge(he,(; id="he-pbe-lumped",metric=:lumped)),:pbe),
            job(merge(he,(; id="he-pbe-nested",strategy=:nested_scf,maxiter=30)),:pbe),
            job(merge(he,(; id="he-pbe-noninteracting",initial=:noninteracting)),:pbe),
            job(merge(he,(; id="he-pbe-fp32",T=Float32,tolerance=1e-3)),:pbe),
        ]
    elseif preset == "extended"
        m4 = vcat(m4_cases("extended"),m4_additional_cases())
        configs = Dict(c.id=>c for c in m4)
        ids = ("li-ion-damped","be-gygi-damped-refined",
               "ne-gygi-damped","water-damped")
        hetero = m4_case("heh-plus","HeH+",:gygi,2.,M4_MOL;shift=-1.5,damping=.35)
        cases = [merge(configs[id],(;maxiter=min(configs[id].maxiter,100)))
                 for id in ids]
        be = configs["be-gygi-damped-refined"]
        be_long = merge(be,(; id="be-gygi-damped-refined-pbe-long"))
        be_440 = merge(be,(; id="be-gygi-damped-refined-pbe-440",maxiter=440))
        return vcat([job(merge(c,(; id="$(c.id)-pbe")), :pbe) for c in (hetero,cases...)],
                    [job(merge(c,(; id="$(c.id)-pbe0")), :pbe0) for c in (hetero,first(cases))],
                    [job(be_long,:pbe),job(be_440,:pbe)])
    end
    throw(ArgumentError("choose core, refinement, options or extended"))
end

function milestone5_study(preset,output; selected=String[])
    env = m4_environment()
    env["implementation"] = "HKQM Milestone 5"
    env["base_commit"] = "e0cd6fe64100b1a322c5968f6865982d6e0794c0"
    existing = isfile(output) ? get(TOML.parsefile(output),"run",[]) : []
    completed = Set(r["id"] for r in existing)
    open(output,"a") do io
        for (; case,functional,xc_q) in milestone5_cases(preset)
            (case.id in completed || (!isempty(selected) && !(case.id in selected))) && continue
            row = milestone4_case(case;environment=env,functional,xc_quadrature=xc_q)
            TOML.print(io,Dict("run"=>[row]);sorted=true)
            flush(io)
            println(case.id," ",row["status"]," ",get(row,"E_total",missing),
                    " ",get(row,"failure_reason",""))
            flush(stdout)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) >= 2 || error("Usage: julia --project benchmark/milestone5.jl PRESET OUTPUT [RUN_ID...]")
    milestone5_study(ARGS[1],ARGS[2];selected=ARGS[3:end])
end
