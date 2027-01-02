using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

# Define a 12-bohr box. Increase npoints to test degree refinement.
grid = ElementGridSymmetricBox(
    12u"bohr";
    nelements=4, npoints=7,
    tail_correction=true,
)

# Use the same Gaussian exponent for the two reference solutions.
alpha = 1u"bohr^-2"

# Compare the Coulomb potential of a unit Gaussian with erf(sqrt(alpha)*r)/r.
poisson = poisson_accuracy(grid; alpha)

# Manufacture a source by applying (-Δ+k²)/(4π) to exp(-alpha*r²).
helmholtz = helmholtz_accuracy(
    grid;
    alpha,
    k=1.2u"bohr^-1", # Screening wavenumber.
)

# Compare the maximum nodal and weighted relative errors on the same grid.
for (name, check) in (("Coulomb", poisson), ("Modified Helmholtz", helmholtz))
    metrics = check.metrics
    println(name, " on ", size(grid))
    println("  Maximum error: ", metrics.max_absolute_error, " ", check.metadata.field_unit)
    println("  Relative weighted L² error: ", metrics.relative_l2_error)
end
