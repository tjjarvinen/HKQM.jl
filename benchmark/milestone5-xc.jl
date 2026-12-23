using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using ForwardDiff, LinearAlgebra, TOML, Unitful, UnitfulAtomic

function milestone5_xc_checks()
    axis = ElementGridVectorLobatto(Float64,ElementVector(-1u"bohr",0u"bohr",1u"bohr"),3)
    records = Dict{String,Any}[]
    for metric in (:exact,:lumped)
        grid = ElementGridArray(axis,axis,axis;mass_matrix=metric)
        ψ = QuantumState(grid,map(r -> .43+.17im+.06r[1]-.03im*r[2],grid))
        δ = QuantumState(grid,map(r -> .20-.03im+.02r[2]-.01im*r[3],grid))
        state(t) = QuantumState(grid,ψ.psi+t.*δ.psi)
        for id in (:lda_x,:lda,:pbe,:pbe0,:b3lyp,:kt2,:blyp)
            xc = XCFunctional(id)
            info = xc_metadata(xc)
            order = minimum(c -> maximum(c.derivatives),info.components)
            q = (6,7,8)
            e(t) = ustrip(u"hartree",xc_energy(xc,state(t);quadrature=q))
            v(t) = real(ustrip(u"hartree",braket(δ,xc_operator(xc,state(t);quadrature=q)*state(t))))
            derivative = ForwardDiff.derivative(e,0.)
            second = ForwardDiff.derivative(t -> ForwardDiff.derivative(e,t),0.)
            f1 = evaluate_xc(xc,.31f0;sigma=.11f0,derivatives=0:1)
            f2 = evaluate_xc(xc,big"0.31";sigma=big"0.11",derivatives=0:1)
            step = [1e-3,1e-4,1e-5,1e-6]
            row = Dict{String,Any}(
                "functional"=>string(id),"metric"=>string(metric),"order"=>order,
                "julia"=>string(VERSION),"wrapper"=>string(info.wrapper_version),
                "libxc"=>string(info.library_version),"backend_type"=>string(info.backend_type),
                "density_threshold"=>[c.density_threshold for c in info.components],
                "sigma_threshold"=>[c.sigma_threshold for c in info.components],
                "quadrature_nodes"=>collect(q),"E_xc_hartree"=>e(0.),
                "first_derivative_hartree"=>derivative,
                "weak_variation_error"=>abs(derivative-4v(0.)),
                "operator_ad_error"=>abs(second-4ForwardDiff.derivative(v,0.)),
                "fd_steps"=>step,
                "first_derivative_fd_errors"=>[abs((e(h)-e(-h))/(2h)-derivative) for h in step],
                "fp32_energy_density_type"=>string(typeof(f1.energy_density)),
                "bigfloat_energy_density_type"=>string(typeof(f2.energy_density)),
                "vanishing_gradient"=>evaluate_xc(xc,.31;sigma=0.).energy_density,
                "low_density"=>evaluate_xc(xc,1e-19;sigma=0.).energy_density)
            if order >= 3
                third = ForwardDiff.derivative(t -> ForwardDiff.derivative(s -> ForwardDiff.derivative(e,s),t),0.)
                v_second = ForwardDiff.derivative(t -> ForwardDiff.derivative(v,t),0.)
                row["third_derivative_hartree"] = third
                row["third_derivative_operator_error"] = abs(third-4v_second)
            end
            push!(records,row)
        end
    end
    return Dict("check"=>records)
end

if abspath(PROGRAM_FILE) == @__FILE__
    open(only(ARGS),"w") do io
        TOML.print(io,milestone5_xc_checks();sorted=true)
    end
end
