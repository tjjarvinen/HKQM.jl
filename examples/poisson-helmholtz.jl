# %% [markdown]
# # Poisson and modified Helmholtz on a box
#
# Use a Gaussian to check the Green operators against full-space answers.
# Both checks measure the effects of restricting the source to a finite box
# and representing it on the grid.

# %%
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

# %% [markdown]
# ## Read the errors
#
# The maximum error identifies the worst grid point. The relative weighted
# L² error measures the discrepancy over the whole grid. The Coulomb field
# is in inverse bohr and the manufactured Helmholtz field is dimensionless.

# %%
function report_gaussian_error(label, result)
    metrics = result.metrics
    println(label, " on ", result.metadata.size)
    println("  Maximum error: ", metrics.max_absolute_error, " ", result.metadata.field_unit)
    println("  Relative weighted L² error: ", metrics.relative_l2_error)
end

# %% [markdown]
# ## Use the same grid for both kernels
#
# The full side length is 12 bohr. Four degree-six Lobatto elements share
# their endpoints, so there are 25 distinct nodes per direction. The default
# exact mass is used to project both integral operators.

# %%
function gaussian_kernels(; nelements=4, npoints=7)
    grid = ElementGridSymmetricBox(12u"bohr"; nelements, npoints, tail_correction=true)
    alpha = 1u"bohr^-2"

    # Start with a unit Gaussian number density. Its Coulomb potential is
    # erf(sqrt(alpha)*r)/r, with a finite limit at the origin.
    poisson = poisson_accuracy(grid; alpha)

    # For the screened kernel, choose the solution exp(-alpha*r²) first.
    # Applying (-Δ + k²)/(4π) to that solution gives the test source.
    # The 4π accounts for the positive Yukawa kernel used by this diagnostic.
    helmholtz = helmholtz_accuracy(grid; alpha, k=1.2u"bohr^-1")

    report_gaussian_error("Coulomb", poisson)
    report_gaussian_error("Modified Helmholtz", helmholtz)
    return (; poisson, helmholtz)
end

# %% [markdown]
# ## Try a refinement
#
# Call `gaussian_kernels(; npoints=9)` in a Julia session to raise the
# polynomial degree at fixed box size and element widths. Compare both error
# measures. To test missing source tails, increase the box size separately
# while keeping a comparable element width.

# %%
if abspath(PROGRAM_FILE) == @__FILE__
    gaussian_kernels()
end
