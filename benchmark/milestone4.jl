using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using AtomsBase, ForwardDiff, LinearAlgebra, Pkg, TOML, Unitful, UnitfulAtomic
using PolynomialBases: interpolation_matrix

using QuadGK: quadgk
using SpecialFunctions: erf, erfc

const M4_RESULTS = joinpath(@__DIR__,"milestone4-results")
const M4_SYSTEMS = TOML.parsefile(joinpath(M4_RESULTS,"systems.toml"))
const M4_H = [-8.,-3.,-1.,0.,1.,3.,8.]
const M4_HE = [-6.,-2.,-.5,0.,.5,2.,6.]
const M4_MOL = [-7.,-3.,-1.,0.,1.,3.,7.]
const M4_BE = [-8.,-3.,-1.1,-.4,-.14,0.,.14,.4,1.1,3.,8.]
const M4_NE = [-6.,-2.,-.75,-.24,-.08,0.,.08,.24,.75,2.,6.]
const M4_WATER = [-7.,-2.8,-1.38,-.55,-.15,0.,.15,.55,1.38,2.8,7.]

function m4_case(id,system,family,parameter,bounds; n=5,q=8,metric=:exact,T=Float64,
                 translation=(0.,0.,0.),box_translation=(0.,0.,0.),strategy=:orbital_residual,
                 initial=:gaussian,shift=-1.,damping=.7,tail=true,aux_refinement=1,
                 tolerance=2e-5,maxiter=180)
    return (; id,system,family,parameter,bounds,n,q,metric,T,translation,box_translation,
            strategy,initial,shift,damping,tail,aux_refinement,tolerance,maxiter)
end

function m4_additional_cases()
    return [
        m4_case("li-ion-damped","Li+",:gygi,2.,[-6.,-2.,-.75,-.3,0.,.3,.75,2.,6.];
                shift=-2.5,damping=.24,n=5,q=11,maxiter=300),
        m4_case("be-gygi-damped-refined","Be",:gygi,2.,M4_BE;
                shift=-2.,damping=.24,n=5,q=12,maxiter=340),
        m4_case("be-gygi-damped-a4","Be",:gygi,4.,M4_BE;
                shift=-2.,damping=.24,n=5,q=12,maxiter=340),
        m4_case("ne-gygi-damped","Ne",:gygi,2.,M4_NE;
                shift=-6.,damping=.20,n=4,q=10,maxiter=300),
        m4_case("ne-gygi-damped-refined","Ne",:gygi,2.,M4_NE;
                shift=-6.,damping=.18,n=5,q=12,maxiter=320),
        m4_case("water-damped","H2O",:gygi,2.,M4_WATER;
                shift=-5.,damping=.20,n=4,q=9,maxiter=250),
        m4_case("h-gaussian-sharp-damped","H",:gaussian,.12,M4_H;
                shift=-.7,damping=.24,n=7,q=15,maxiter=300),
        m4_case("he-gaussian-mid-damped","He",:gaussian,.13,M4_HE;
                damping=.24,n=7,q=15,maxiter=300),
        m4_case("he-gaussian-sharp-damped","He",:gaussian,.06,M4_HE;
                damping=.24,n=7,q=15,maxiter=300),
        m4_case("he-harrison-sharp-damped","He",:harrison,.06,M4_HE;
                damping=.24,n=7,q=15,maxiter=300),
    ]
end

function m4_cases(preset)
    preset == "refinement" && return m4_refinement_cases()
    preset == "additional" && return m4_additional_cases()
    preset in ("quick","representative","extended") || error("unknown preset $preset")
    jobs = [
        m4_case("h-gygi", "H", :gygi, 2., M4_H; shift=-.7),
        m4_case("he-ion-gygi", "He+", :gygi, 1., M4_HE; shift=-2.),
        m4_case("he-gygi", "He", :gygi, 2., M4_HE),
        m4_case("h2-harrison", "H2", :harrison, .4, M4_MOL; shift=-.8),
        m4_case("h2-gaussian", "H2", :gaussian, .4, M4_MOL; shift=-.8),
    ]
    preset == "quick" && return jobs
    for (name,bounds,shift) in (("H",M4_H,-.7),("He",M4_HE,-1.)),
        (family,parameter) in ((:gygi,2.),(:harrison,.4),(:gaussian,.4))
        Z = name == "H" ? 1 : 2
        value = family === :gygi ? parameter : parameter/Z
        id = "$(lowercase(name))-$family"
        family === :gygi || push!(jobs,m4_case(id,name,family,value,bounds;shift))
        coarse = filter(!iszero,bounds)
        fine = sort(vcat(bounds,[-.5,.5]./Z))
        for (factor,b,n) in (("h-coarse",coarse,5),("h-fine",fine,5),
                              ("p-low",bounds,4),("p-high",bounds,7))
            push!(jobs,m4_case("$id-$factor",name,family,value,b;shift,n))
        end
        for param in (family === :gygi ? (1.,4.,6.,8.) : (.26/Z,.12/Z))
            ref = param < .16 || (family === :gygi && param >= 6) ? fine : bounds
            push!(jobs,m4_case("$id-strength-$param",name,family,param,ref;shift,q=12))
        end
    end
    append!(jobs,[
        m4_case("h-extent-small","H",:gygi,2.,[-5.,-3.,-1.,0.,1.,3.,5.];shift=-.7),
        m4_case("h-extent-large","H",:gygi,2.,[-12.,-8.,-3.,-1.,0.,1.,3.,8.,12.];shift=-.7),
        m4_case("h-harrison-narrow-q8","H",:harrison,.12,M4_H;shift=-.7),
        m4_case("h-harrison-narrow-q18","H",:harrison,.12,M4_H;shift=-.7,q=18),
        m4_case("h-harrison-off-node","H",:harrison,.4,M4_H;shift=-.7,translation=(.16,-.19,.13)),
        m4_case("h-harrison-co-translation","H",:harrison,.4,M4_H;shift=-.7,
                translation=(.16,-.19,.13),box_translation=(.16,-.19,.13)),
        m4_case("h2-historical-width","H2",:harrison,.26,M4_MOL;shift=-.8,n=7,q=14),
        m4_case("h2-harrison-off-node","H2",:harrison,.4,M4_MOL;shift=-.8,translation=(.11,.16,.17)),
        m4_case("h2-harrison-p-high","H2",:harrison,.4,M4_MOL;shift=-.8,n=7),
        m4_case("he-gygi-lumped","He",:gygi,2.,M4_HE;metric=:lumped),
        m4_case("he-gygi-nested","He",:gygi,2.,M4_HE;strategy=:nested_scf,maxiter=60),
        m4_case("he-gygi-noninteracting","He",:gygi,2.,M4_HE;initial=:noninteracting),
        m4_case("h2-harrison-lumped","H2",:harrison,.4,M4_MOL;shift=-.8,metric=:lumped),
        m4_case("h-fp32","H",:gygi,2.,M4_H;shift=-.7,T=Float32,tolerance=1e-3),
        m4_case("h-gygi-kernel","H",:gygi,2.,M4_H;shift=-.7,aux_refinement=2,tolerance=2e-5),
        m4_case("h-gygi-tight","H",:gygi,2.,M4_H;shift=-.7,tolerance=1e-7),
        m4_case("li-ion","Li+",:gygi,2.,M4_HE;shift=-2.5,n=6,q=10),
        m4_case("be-gygi","Be",:gygi,2.,M4_BE;shift=-2.,n=4,q=10,maxiter=140),
        m4_case("be-gygi-refined","Be",:gygi,2.,M4_BE;shift=-2.,n=5,q=10,maxiter=180),
        m4_case("be-harrison","Be",:harrison,.10,M4_BE;shift=-2.,n=4,q=10,maxiter=140),
        m4_case("ne-gygi","Ne",:gygi,2.,M4_NE;shift=-6.,damping=.5,n=4,q=10,maxiter=120),
        m4_case("h2-ion","H2+",:gygi,2.,M4_MOL;shift=-1.3),
        m4_case("heh-ion","HeH+",:gygi,2.,M4_MOL;shift=-1.4,n=6,q=10),
        m4_case("water","H2O",:gygi,2.,M4_WATER;shift=-5.,damping=.5,n=4,q=9,maxiter=110),
    ])
    if preset == "extended"
        append!(jobs,[
            m4_case("ne-gygi-refined","Ne",:gygi,4.,M4_NE;shift=-6.,damping=.5,n=5,q=13,maxiter=220),
            m4_case("be-gygi-sharp","Be",:gygi,4.,M4_BE;shift=-2.,n=6,q=14,maxiter=250),
            m4_case("h2-historical-refined","H2",:harrison,.26,sort(vcat(M4_MOL,[-.7,.7]));shift=-.8,n=7,q=16),
            m4_case("h-high-accuracy","H",:gygi,2.,[-12.,-8.,-3.,-1.,-.5,0.,.5,1.,3.,8.,12.];
                    shift=-.7,n=7,q=14,tolerance=2e-8),
        ])
    end
    return jobs
end

function m4_refinement_cases()
    jobs = []
    # The primary sweep retains its original damping, including stalled runs.
    # These repeats use a smaller fixed step across each matched sequence.
    for (name,bounds,shift) in (("H",M4_H,-.7),("He",M4_HE,-1.)),
        (family,parameter) in ((:gygi,2.),(:harrison,.4),(:gaussian,.4))
        Z = name == "H" ? 1 : 2
        value = family === :gygi ? parameter : parameter/Z
        id = "$(lowercase(name))-$family-damped"
        coarse = filter(!iszero,bounds)
        fine = sort(vcat(bounds,[-.5,.5]./Z))
        for (factor,b,n) in (("h-coarse",coarse,5),("h-mid",bounds,5),("h-fine",fine,5),
                              ("p-high",bounds,7))
            push!(jobs,m4_case("$id-$factor",name,family,value,b;shift,n,damping=.24,maxiter=360))
        end
    end
    append!(jobs,[
        m4_case("h-gygi-a6-damped","H",:gygi,6.,sort(vcat(M4_H,[-.5,.5]));
                shift=-.7,damping=.24,maxiter=350,q=12),
        m4_case("h-gygi-a8-damped","H",:gygi,8.,sort(vcat(M4_H,[-.5,.5]));
                shift=-.7,damping=.24,maxiter=350,q=12),
        m4_case("h-high-accuracy-damped","H",:gygi,2.,[-12.,-8.,-3.,-1.,-.5,0.,.5,1.,3.,8.,12.];
                shift=-.7,damping=.22,n=7,q=14,tolerance=2e-8,maxiter=400),
        m4_case("h2-historical-width-damped","H2",:harrison,.26,M4_MOL;
                shift=-.8,damping=.24,n=7,q=14,maxiter=350),
        m4_case("h2-historical-refined-damped","H2",:harrison,.26,sort(vcat(M4_MOL,[-.7,.7]));
                shift=-.8,damping=.2,n=7,q=16,maxiter=350),
    ])
    return jobs
end

m4_energy(x) = ustrip(u"hartree",x)
m4_array(t) = collect(map(collect,t))

function m4_model(job)
    x = job.T(job.parameter)
    job.family === :gygi && return Gygi(a=x)
    job.family === :harrison && return Harrison(c=x)
    job.family === :gaussian && return GaussianNucleus(c=x)
    error("unknown nuclear family $(job.family)")
end

function m4_radial(n)
    r = n.radial
    r isa QuantumSystem.GygiRadial &&
        return Dict("a"=>r.a,"b"=>r.b,"length_bohr"=>inv(r.a*n.Z))
    return Dict("c_bohr"=>r.c,"length_bohr"=>r.c)
end

function m4_seeds(geometry, configuration, T)
    if length(geometry) != 3 || configuration.occupied_count != 5
        return QuantumSystem.atomic_seed_terms(geometry,configuration.occupied_count,T)
    end
    # Water in the xz plane. Include an O core, a distinct O s shell,
    # one out-of-plane p term, and two O–H combinations.
    o,h1,h2 = geometry
    term(n,a,l=(0,0,0);coefficient=1) = CartesianGaussian(n.center,T(a);angular=l,coefficient)
    return (term(o,32),term(o,2),term(o,1.2,(0,1,0)),
            (term(o,1.5,(1,0,0)),term(h1,.65;coefficient=.6),term(h2,.65;coefficient=-.6)),
            (term(o,1.5,(0,0,1)),term(h1,.65;coefficient=.6),term(h2,.65;coefficient=.6)))
end

m4_terms(term::CartesianGaussian) = (term,)
m4_terms(terms) = terms
m4_seed_record(seeds) = [
    [Dict("center_bohr"=>collect(g.center),"alpha_inv_bohr2"=>g.alpha,
          "angular"=>collect(g.angular),"coefficient"=>g.coefficient) for g in m4_terms(orbital)]
    for orbital in seeds
]

function m4_resolution(grid,nucleus,width)
    return map(1:3) do d
        values = grid.r[d]
        x = nucleus.center[d]
        distances = abs.(values .- x)
        i = argmin(distances)
        j = clamp(searchsortedlast(values,x),1,length(values)-1)
        axis = grid.elements[d]
        bounds = [ustrip.(u"bohr",element_bounds(e)) for e in axis.elements]
        near = findall(b -> b[1] <= x <= b[2],bounds)
        spacings = diff(values)
        spans = findall(k -> values[k] <= x+width && values[k+1] >= x-width,eachindex(spacings))
        core = findall(k -> values[k] <= x+1/nucleus.Z && values[k+1] >= x-1/nucleus.Z,eachindex(spacings))
        Δ = maximum(spacings[spans])
        return Dict("element_count"=>length(bounds),"element_indices"=>near,
                    "element_bounds_bohr"=>m4_array(bounds[near]),
                    "element_nodes"=>length.(axis.elements[near]),"axis_nodes"=>length(values),
                    "relative_position"=>[(x-bounds[k][1])/(bounds[k][2]-bounds[k][1]) for k in near],
                    "interface"=>length(near)==2,"nearest_node_delta_bohr"=>x-values[i],
                    "left_spacing_bohr"=>i>1 ? spacings[i-1] : 0.,
                    "right_spacing_bohr"=>i<length(values) ? spacings[i] : 0.,
                    "bracketing_spacing_bohr"=>spacings[j],"smoothing_max_spacing_bohr"=>Δ,
                    "core_max_spacing_bohr"=>maximum(spacings[core]),
                    "spacing_over_smoothing"=>Δ/width,"Z_core_spacing"=>nucleus.Z*maximum(spacings[core]),
                    "Z_element_sizes"=>[nucleus.Z*(b[2]-b[1]) for b in bounds[near]],
                    "face_clearance_bohr"=>[x-first(values),last(values)-x])
    end
end

function m4_axis_interpolation(axis,x)
    e,i = first(pair for pair in zip(axis.elements,HelmholtzKernel.element_ranges(axis))
                if first(element_bounds(pair[1])) <= x*u"bohr" <= last(element_bounds(pair[1])))
    t = [(x-e.shift)/e.scaling]
    basis = e.basis
    Q = interpolation_matrix(t,basis.nodes,basis.baryweights)
    return i,vec(Q),vec(Q*get_derivative_matrix(e))
end

function m4_sample(grid,ψ,point)
    xyz = map(m4_axis_interpolation,Tuple(grid.elements),point)
    indices = map(first,xyz)
    function contract(d)
        w = ntuple(i -> xyz[i][d == i ? 3 : 2],3)
        return sum(ψ[I,J,K]*w[1][i]*w[2][j]*w[3][k]
                   for (i,I) in enumerate(indices[1]),(j,J) in enumerate(indices[2]),(k,K) in enumerate(indices[3]))
    end
    return contract(0),ntuple(contract,3)
end

function m4_density!(row,grid,result)
    orth = result.configuration.occupation
    one = orth == 1
    orbitals = one ? result.solver.states : collect(result.solver.occupied)
    nuclei = result.nuclear_potential.nuclei
    lo = [ustrip(u"bohr",last(element_bounds(first(axis.elements)))) for axis in grid.elements]
    hi = [ustrip(u"bohr",first(element_bounds(last(axis.elements)))) for axis in grid.elements]
    in_outer(x,y,z) = any(i -> (x,y,z)[i] <= lo[i] || (x,y,z)[i] >= hi[i],1:3)
    outer = LocalPotential((x,y,z) -> in_outer(x,y,z) ? 1 : 0;unit=NoUnits)
    population = sum(real(braket(ψ,ψ)) for ψ in orbitals)
    row["electron_integral"] = orth*population
    row["boundary_fraction"] = sum(real(braket(ψ,outer,ψ)) for ψ in orbitals)/population
    row["boundary_inner_faces_bohr"] = [lo,hi]
    ρ = sum(abs2.(ψ.psi) for ψ in orbitals)
    row["boundary_max_nodal_density"] = orth*maximum(ρ[I] for I in CartesianIndices(ρ) if in_outer(grid[Tuple(I)...]...))

    profiles = []
    analytic = one && length(nuclei) == 1 && first(nuclei).radial isa QuantumSystem.GygiRadial
    if analytic
        n = only(nuclei)
        smooth = QuantumState(grid,map(r -> gygi_orbital(n,r...),grid))
        point = QuantumState(grid,map(r -> sqrt(n.Z^3/π)*exp(-n.Z*norm(r .- n.center)),grid))
        row["overlap_analytic_smooth"] = abs(braket(only(orbitals),smooth))/norm(smooth)
        row["overlap_analytic_point"] = abs(braket(only(orbitals),point))/norm(point)
    end
    for n in nuclei,axis in (1,3),zr in (.117,.53,1.37,2.71,4.13)
        point = ntuple(i -> n.center[i]+(i==axis ? zr/n.Z : 0),3)
        all(i -> first(grid.r[i]) < point[i] < last(grid.r[i]),1:3) || continue
        samples = [m4_sample(grid,ψ.psi,point) for ψ in orbitals]
        ρ = orth*sum(p -> abs2(p[1]),samples)
        ∇ρ = [2orth*sum(p -> real(conj(p[1])*p[2][i]),samples) for i in 1:3]
        probe = Dict{String,Any}("atom"=>n.index,"axis"=>axis,"zr"=>zr,
                                 "coordinates_bohr"=>collect(point),"density"=>ρ,"density_gradient"=>∇ρ)
        if analytic
            center = collect(point)
            f(x) = abs2(gygi_orbital(n,x...))
            probe["analytic_smooth_density"] = f(center)
            probe["analytic_smooth_density_gradient"] = ForwardDiff.gradient(f,center)
            probe["analytic_point_density"] = (n.Z^3/π)*exp(-2zr)
            probe["analytic_point_density_gradient"] =
                [i == axis ? -2n.Z*probe["analytic_point_density"] : 0. for i in 1:3]
        end
        push!(profiles,probe)
    end
    row["density_probes"] = profiles
    if length(nuclei) == 1
        n = only(nuclei)
        limit = minimum(min(n.center[i]-first(grid.r[i]),last(grid.r[i])-n.center[i]) for i in 1:3)
        radii = range(0.,limit;length=241)[2:end-1]
        groups = n.Z == 10 && length(orbitals)==5 ? [1:1,2:2,3:5] : [i:i for i in eachindex(orbitals)]
        row["radial_profile_spacing_bohr"] = step(range(0.,limit;length=241))
        row["orbital_radial_maxima_bohr"] = map(groups) do block
            radial = map(radii) do r
                r^2*sum(abs2(first(m4_sample(grid,orbitals[i].psi,
                           ntuple(d -> n.center[d]+(d==axis ? r : 0),3))))
                        for i in block, axis in 1:3)
            end
            radii[argmax(radial)]
        end
    end
    return row
end

function m4_environment()
    deps = Dict(dep.name=>string(dep.version) for dep in values(Pkg.dependencies())
                if dep.is_direct_dep && !isnothing(dep.version))
    return Dict("julia_version"=>string(VERSION),"dependency_versions"=>deps,
                "git_commit"=>strip(read(`git -C $(@__DIR__) rev-parse HEAD`,String)),
                "git_dirty"=>!isempty(read(`git -C $(@__DIR__) status --porcelain --untracked-files=no`,String)),
                "machine"=>Sys.MACHINE,"cpu"=>Sys.CPU_NAME,"julia_threads"=>Threads.nthreads(),
                "blas_threads"=>BLAS.get_num_threads(),"timing"=>"wall, includes first-use compilation",
                "implementation"=>"HKQM Milestone 4")
end

"""
    milestone4_case(job; environment=m4_environment(), diagnostics=true)

Run one configured isolated case. Return a serializable record, including
the stop reason and partial energies for unconverged solver results.
"""
function milestone4_case(job;environment=m4_environment(),diagnostics=true,interruption=nothing,
                         functional=nothing,xc_quadrature=job.q)
    system = M4_SYSTEMS[job.system]
    T = job.T
    positions = [T.(r .+ job.translation) for r in system["coordinates"]]
    atoms = [Atom(Symbol(s),r .* u"bohr") for (s,r) in zip(system["symbols"],positions)]
    structure = isolated_system(atoms)
    config = electronic_configuration(structure;charge=system["charge"])
    boundaries = [T.(job.bounds .+ job.box_translation[d]) for d in 1:3]
    # Keep one shared axis object for identical coordinates.
    axis_cache = Dict()
    options = (; maxiter=job.maxiter,shift=job.shift,damping=job.damping,
                energy_tol=nothing,overlap_tol=nothing,residual_tol=job.tolerance,verbosity=0)
    one = config.occupation == 1
    init_options = (; residual_tol=job.tolerance/4,maxiter=240)
    inner_options = (; residual_tol=job.tolerance/4,maxiter=180,
                     energy_tol=nothing,overlap_tol=nothing)
    row = Dict{String,Any}(
        "id"=>job.id,"system_id"=>job.system,"geometry_id"=>job.system*"-v1",
        "atomic_numbers"=>system["Z"],"coordinates_bohr"=>positions,
        "translation_bohr"=>collect(job.translation),"box_translation_bohr"=>collect(job.box_translation),
        "configuration"=>Dict(string(k)=>v isa Symbol ? string(v) : v for (k,v) in pairs(config)),
        "method"=>one ? "Schrödinger" : "RHF","family"=>string(job.family),
        "requested_parameter"=>T(job.parameter),"external_sources"=>String[],
        "initialization"=>string(job.initial),"strategy"=>one ? "fixed-shift residual" : string(job.strategy),
        "numeric_type"=>string(T),"mass_metric"=>string(job.metric),
        "element_boundaries_bohr"=>boundaries,"axis_bounds_bohr"=>[[first(b),last(b)] for b in boundaries],
        "degrees"=>[fill(job.n-1,length(b)-1) for b in boundaries],
        "unique_dof"=>prod(b -> (length(b)-1)*(job.n-1)+1,boundaries),
        "local_quadrature"=>job.metric === :exact ? "Gauss–Legendre" : "shared Lobatto nodal",
        "local_quadrature_nodes"=>job.metric === :exact ? job.q : job.n,
        "product_quadrature_nodes"=>job.metric === :exact ? cld(3(job.n-1)+1,2) : job.n,
        "green_tail"=>job.tail,"shift_hartree"=>job.shift,
        "residual_tol"=>job.tolerance,"energy_tol"=>"disabled","overlap_tol"=>"disabled",
        "damping"=>job.damping,"maxiter"=>job.maxiter,"environment"=>environment,
        "green_refinement"=>job.aux_refinement,
        "function_evaluation"=>"direct at quadrature nodes",
        "reference_candidates"=>["psi4-$(job.system)-cc-pV5Z"])
    if !isnothing(functional)
        row["method"] = "RKS"
        row["functional_selector"] = string(functional)
        row["xc_quadrature_nodes"] = xc_quadrature
        row["xc_quadrature"] = "element Gauss–Legendre"
        row["reference_candidates"] = ["psi4-$(job.system)-$functional-$basis-99x590"
                                       for basis in ("cc-pVTZ","cc-pVQZ","cc-pV5Z")]
    end
    if !isnothing(interruption)
        row["status"] = "time_budget"
        row["converged"] = false
        row["failure_reason"] = interruption.reason
        row["elapsed_seconds_lower_bound"] = interruption.seconds
        return row
    end
    started = time_ns()
    try
        setup = @timed begin
            axes = map(boundaries) do b
                get!(axis_cache,Tuple(b)) do
                    ElementGridVectorLobatto(T,ElementVector((b .* u"bohr")...),job.n)
                end
            end
            default = HelmholtzKernel.default_auxiliary_grid(T,u"bohr")
            aux = job.aux_refinement == 1 ? default :
                HelmholtzKernel.AuxiliaryGrid(T,default.bounds,default.counts .* job.aux_refinement)
            ElementGridArray(axes...;mass_matrix=job.metric,tail_correction=job.tail,tgrid=aux)
        end
        grid = setup.value
        row["grid_seconds"] = setup.time
        row["grid_allocated_bytes"] = setup.bytes
        row["green_auxiliary_bounds_inv_bohr"] = collect(grid.auxiliary_bounds)
        row["green_auxiliary_counts"] = grid.auxiliary_counts
        row["green_construction_precision_bits"] = grid.construction_precision
        row["green_kernel_type"] = string(eltype(first(grid.Ttensor).Tmat))
        model = m4_model(job)
        attraction = @timed NuclearPotential(structure,model)
        v = attraction.value
        row["potential_resolution_seconds"] = attraction.time
        row["resolved_nuclei"] = [m4_radial(n) for n in v.nuclei]
        row["local_resolution"] = [m4_resolution(grid,n,m4_radial(n)["length_bohr"]) for n in v.nuclei]
        row["E_nn"] = m4_energy(nuclear_repulsion(v))
        seeds = m4_seeds(v.nuclei,config,T)
        row["initial_gaussians"] = m4_seed_record(seeds)
        initial = @timed gaussian_orbitals(grid,seeds)
        row["gaussian_setup_seconds"] = initial.time
        special = one ? (;) : (;strategy=job.strategy,initial=job.initial,
                                initialization_options=init_options,inner_options)
        if !one
            row["inner_residual_tol"] = inner_options.residual_tol
            row["inner_maxiter"] = inner_options.maxiter
            row["initialization_residual_tol"] = init_options.residual_tol
            row["initialization_maxiter"] = init_options.maxiter
        end
        solve_method = isnothing(functional) ? electronic_structure : dft
        xc_options = if isnothing(functional)
            (;)
        else
            xc = XCFunctional(functional)
            metadata = xc_metadata(xc)
            row["libxc_wrapper"] = string(metadata.wrapper_version)
            row["libxc_library"] = string(metadata.library_version)
            row["xc_backend_type"] = string(metadata.backend_type)
            row["exact_exchange_fraction"] = metadata.exact_exchange
            row["xc_components"] = [Dict(
                "identifier"=>string(c.identifier),"name"=>c.name,
                "family"=>string(c.family),"kind"=>string(c.kind),
                "derivatives"=>collect(c.derivatives),"flags"=>collect(string.(c.flags)),
                "density_threshold"=>c.density_threshold,"sigma_threshold"=>c.sigma_threshold,
            ) for c in metadata.components]
            (; functional=xc,xc_quadrature)
        end
        solve = @timed solve_method(structure;grid,nuclear_potential=v,charge=config.charge,
            initial_orbitals=initial.value,local_options=(;quadrature=job.q),options...,special...,xc_options...)
        r = solve.value
        solver = r.solver
        row["solve_seconds"] = solve.time
        row["solve_allocated_bytes"] = solve.bytes
        row["status"] = string(solver.status)
        row["converged"] = solver.converged
        solver.converged || (row["failure_reason"] = string(solver.status))
        row["iterations"] = solver.iterations
        row["E_el"] = m4_energy(r.electronic_energy)
        row["E_total"] = m4_energy(r.total_energy)
        row["occupied_energies"] = m4_energy.(solver.energies)
        diag = solver.diagnostics
        row["solver_seconds"] = diag.seconds
        row["state_bytes"] = diag.state_bytes
        row["workspace_bytes"] = one ? diag.global_scratch_bytes+diag.potential_workspace_bytes : diag.workspace_bytes
        row["orthogonality_error"] = diag.orthogonality
        row["residuals_hartree"] = m4_energy.(one ? diag.differential_residuals : diag.residuals)
        row["block_residual_hartree"] = norm(row["residuals_hartree"])
        if one
            kinetic = m4_energy(kinetic_expectation(only(solver.states)))
            row["energy_components"] = Dict("kinetic"=>kinetic,"external"=>row["E_el"]-kinetic,
                                           "hartree"=>0.,"exchange"=>0.)
            row["integral_residuals"] = diag.integral_residuals
            row["helmholtz_applications"] = diag.helmholtz_applications
            if length(v.nuclei) == 1
                row["analytic_point_E"] = -only(v.nuclei).Z^2/2
                job.family === :gygi && (row["analytic_smooth_E"] = row["analytic_point_E"])
            end
        else
            row["energy_components"] = Dict(string(k)=>m4_energy(e) for (k,e) in pairs(solver.energy) if !isnothing(e))
            row["fock_seconds"] = diag.fock_seconds
            row["nested_seconds"] = diag.inner_seconds
            row["applications"] = Dict(string(k)=>a for (k,a) in pairs(diag.applications))
            if !isnothing(diag.initialization)
                row["noninteracting_seconds"] = diag.initialization.seconds
                row["noninteracting_iterations"] = diag.initialization.iterations
            end
        end
        homo = maximum(row["occupied_energies"])
        if homo < 0
            row["kappa_inv_bohr"] = sqrt(-2homo)
            row["kappa_padding"] = row["kappa_inv_bohr"]*
                minimum(minimum(d["face_clearance_bohr"]) for n in row["local_resolution"] for d in n)
        end
        row["setup_solve_seconds"] = (time_ns()-started)/1e9
        if diagnostics
            try
                m4_density!(row,grid,r)
            catch e
                e isa InterruptException && rethrow()
                row["diagnostics_error"] = sprint(showerror,e)
            end
        end
    catch e
        e isa InterruptException && rethrow()
        row["status"] = "failed"
        row["converged"] = false
        row["failure_reason"] = sprint(showerror,e)
    end
    row["elapsed_seconds"] = (time_ns()-started)/1e9
    return row
end

"""
    milestone4_study(jobs; output, on_result=identity, resume=true)

Append one TOML record per attempt, skip existing IDs when resuming, and
invoke the callback after recording each result.
"""
function milestone4_study(jobs;output,on_result=identity,resume=true,environment=m4_environment())
    existing = resume && isfile(output) ? get(TOML.parsefile(output),"run",[]) : []
    completed = Set(r["id"] for r in existing)
    open(output,resume ? "a" : "w") do io
        for job in jobs
            job.id in completed && continue
            row = milestone4_case(job;environment)
            TOML.print(io,Dict("run"=>[row]);sorted=true)
            flush(io)
            push!(completed,job.id)
            on_result(row)
        end
    end
    return output
end

"""
    milestone4_potential_checks(T=Float64)

Independent radial quadrature of the Harrison moments, signed Gaussian
normalization and the Gygi analytic orbital norms and differential equation.
"""
function milestone4_potential_checks(T=Float64)
    t = zero(T)
    piT = T(π)
    integration_tol = 32eps(T)
    moments = [first(quadgk(x -> -x^(1+n)*erfc(x) +
                            x^(2+n)*(exp(-x^2)+16exp(-4x^2))/(3sqrt(piT)),
                            t,one(T),T(Inf);atol=integration_tol)) for n in 0:2]
    source = GaussianSource((t,t,t),T(-.7);c=T(.4))
    mass = first(quadgk(r -> 4piT*r^2*gaussian_charge_density(source,r,t,t),
                        t,one(T),T(Inf);rtol=integration_tol))
    h = isolated_system([Atom(:H,fill(t*u"bohr",3))])
    gygi = map(T.([1,2,4,6,8])) do a
        v = NuclearPotential(h,Gygi(;a))
        b = only(v.nuclei).radial.b
        f(r) = exp(-r*erf(a*r)+b*exp(-(a*r)^2))/sqrt(piT)
        normal = first(quadgk(r -> 4piT*r^2*f(r)^2,t,T(.2),T(2),T(Inf);rtol=integration_tol))
        error = maximum(T.([.01,.16,1.3,20.])) do r
            d1 = ForwardDiff.derivative(f,r)
            d2 = ForwardDiff.derivative(x -> ForwardDiff.derivative(f,x),r)
            abs((d2/2+d1/r)/f(r)-T(.5)-v(r,t,t))
        end
        origin = ForwardDiff.gradient(v,zeros(T,3))
        return Dict("a"=>a,"b"=>b,"norm_error"=>normal-1,"equation_error_hartree"=>error,
                    "origin_gradient"=>origin,"tail_scaled_error"=>T(100)*v(T(100),t,t)+1)
    end
    return Dict("numeric_type"=>string(T),"harrison_radial_moments"=>moments,
                "gaussian_charge_error"=>mass-source.q,"gygi"=>gygi)
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1)
    preset = isempty(ARGS) ? "quick" : ARGS[1]
    if preset == "potentials"
        output = length(ARGS) < 2 ? joinpath(M4_RESULTS,"potential-checks.toml") : ARGS[2]
        open(output,"w") do io
            TOML.print(io,Dict("check"=>[milestone4_potential_checks(T) for T in (Float64,Float32)]);sorted=true)
        end
        exit()
    end
    output = length(ARGS) < 2 ? joinpath(M4_RESULTS,"runs.toml") : ARGS[2]
    selected = Set(ARGS[3:end])
    jobs = filter(j -> isempty(selected) || j.id in selected,m4_cases(preset))
    isempty(jobs) && error("no matching run IDs")
    milestone4_study(jobs;output,on_result=r -> println(r["id"]," ",r["status"]," ",
                                                      get(r,"E_total",get(r,"failure_reason",""))))
end
