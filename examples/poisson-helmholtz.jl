using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

# Raise npoints at fixed box size to test degree refinement. To test missing
# source tails, enlarge the box separately at a comparable element width.
grid = ElementGridSymmetricBox(12u"bohr"; nelements=4, npoints=7, tail_correction=true)
alpha = 1u"bohr^-2"

# The Coulomb reference for a unit Gaussian is erf(sqrt(alpha)*r)/r.
poisson = poisson_accuracy(grid; alpha)

# Manufacture a source by applying (-Δ+k²)/(4π) to exp(-alpha*r²).
helmholtz = helmholtz_accuracy(grid; alpha, k=1.2u"bohr^-1")

for (name, check) in (("Coulomb", poisson), ("Modified Helmholtz", helmholtz))
    metrics = check.metrics
    println(name, " on ", size(grid))
    println("  Maximum error: ", metrics.max_absolute_error, " ", check.metadata.field_unit)
    println("  Relative weighted L² error: ", metrics.relative_l2_error)
end
