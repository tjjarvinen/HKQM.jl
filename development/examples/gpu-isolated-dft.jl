import HKQM
using HKQM: UnitfulAtomic, @u_str
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using HKQM.QuantumSystem.AtomsBase: Atom, isolated_system

include(joinpath(@__DIR__,"..","..","test","milestone6-device.jl"))
m6_storage === Array && error("select --amdgpu or --cuda")
cpu_xc,device_xc = m6_functionals(:pbe0)
try
    edges = [-6.,-2.,-.5,0.,.5,2.,6.] .* u"bohr"
    axis = ElementGridVectorLobatto(ElementVector(edges...),5)
    grid = ElementGridArray(axis,axis,axis;array_type=m6_storage,
                            mass_matrix=:exact,tail_correction=true)
    helium = isolated_system([Atom(:He,zeros(3).*u"bohr")])
    result = dft(helium;grid,nuclear_potential=Gygi(a=2.),functional=device_xc,
                 local_options=(;quadrature=8),xc_quadrature=8,xc_batch_size=4,
                 maxiter=150,shift=-1.,damping=.7,energy_tol=nothing,
                 overlap_tol=nothing,residual_tol=2e-5,verbosity=0)
    println(result.solver)
    println("Total energy ",result.total_energy)
    println("Orbital residual ",result.solver.diagnostics.residual)
    result.solver.converged || error("isolated helium did not converge")
finally
    close(device_xc)
    close(cpu_xc)
end
