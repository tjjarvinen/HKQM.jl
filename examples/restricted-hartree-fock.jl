using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

grid = ElementGridSymmetricBox(12.0u"bohr", 2, 6; mass_matrix=:exact)
well(x,y,z) = -6exp(-(0.25x^2 + 0.7y^2 + 0.9z^2))
h = HamiltonOperator(LocalPotential(well))

result = rhf(h, 2; grid, strategy=:orbital_residual, shift=-4, damping=0.7)
@show result.status result.energies result.energy result.diagnostics.residual

# Restart from the converged occupied block with the alternative strategy.
restart = rhf(h, result.occupied; strategy=:nested_scf, shift=-4, damping=0.7,
              inner_options=(; residual_tol=1e-7), verbosity=0)
@show restart
