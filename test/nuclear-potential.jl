using Tullio
using LinearAlgebra: norm

@testset "Nuclear potential" begin
    ceg = ElementGridSymmetricBox(5u"Å", 4, 24)
    # Reproduce the historical width with the corrected attractive radial model.
    c = cbrt(0.00435 * 1e-6 / 6^5)
    V = nuclear_potential_harrison_approximation(ceg, zeros(3)*u"bohr", "C";c)
    r = norm(ceg[1,2,3,3,3,3])*ustrip(u"bohr",1u"Å")
    x = r/c
    ref = -6/c * (erf(x)/x + (exp(-x^2)+16exp(-4x^2))/(3sqrt(π)))
    @test V.vals[1,2,3,3,3,3] ≈ ref

    tn = test_nuclear_potential(5u"Å", 4, 64, 64; mode="preset")
    @test abs( (tn["integral"] - tn["total reference"]) / tn["total reference"]) < 1e-6
end