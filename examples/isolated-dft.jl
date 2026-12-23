using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using AtomsBase, ForwardDiff, LinearAlgebra, Unitful, UnitfulAtomic

function dft_example()
    he = isolated_system([Atom(:He,zeros(3).*u"bohr")])
    h2 = isolated_system([Atom(:H,[0.,0.,z].*u"bohr") for z in (-.7,.7)])
    pbe = XCFunctional(:gga_x_pbe,:gga_c_pbe)
    for (system,bounds,nuclear_potential,xc,shift) in
        ((he,[-6.,-2.,-.5,0.,.5,2.,6.],Gygi(a=2.),pbe,-1.),
         (h2,[-7.,-3.,-1.,0.,1.,3.,7.],Harrison(c=.4),XCFunctional(:pbe0),-.8))
        axis = ElementGridVectorLobatto(Float64,ElementVector((bounds .* u"bohr")...),5)
        grid = ElementGridArray(axis,axis,axis;mass_matrix=:exact,tail_correction=true)
        result = dft(system;grid,nuclear_potential,functional=xc,charge=0,
                     initial=:gaussian,strategy=:orbital_residual,shift,damping=.7,
                     verbosity=0,energy_tol=nothing,overlap_tol=nothing,residual_tol=2e-5,
                     local_options=(;quadrature=8),xc_quadrature=8)
        println(result.solver.status,"  total ",result.total_energy,"  Ritz ",result.solver.energies)
        println(result.solver.energy)

        ψ = only(result.solver.occupied)
        scaled(t) = QuantumState(grid,(1+t).*ψ.psi)
        energy(t) = ustrip(u"hartree",xc_energy(xc,scaled(t);quadrature=8))
        potential(t) = real(ustrip(u"hartree",braket(ψ,xc_operator(xc,scaled(t);quadrature=8)*ψ)))
        @show ForwardDiff.derivative(energy,0.)
        @show ForwardDiff.derivative(potential,0.)
    end

    # Pointwise fixed density, in atomic units. Some Libxc builds end at FXC.
    order = minimum(c -> maximum(c.derivatives),xc_metadata(pbe).components)
    @show evaluate_xc(pbe,.3f0;sigma=.1f0,derivatives=0:min(3,order))
    try
        evaluate_xc(pbe,.3;sigma=.1,derivatives=4)
    catch e
        println(sprint(showerror,e))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    dft_example()
end
