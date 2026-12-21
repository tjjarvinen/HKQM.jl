module QuantumSystem
    using AtomsBase
    using ArgCheck
    using Distributed
    using KernelAbstractions
    import LinearAlgebra: dot, ⋅
    import LinearAlgebra: cross, ×
    using LinearAlgebra: diag
    import LinearAlgebra: normalize!
    using LinearAlgebra: normalize!
    using Unitful
    using UnitfulAtomic
    import SpecialFunctions: erf
    using SpecialFunctions: erf
    using ..HelmholtzKernel

    export AbstractOperator

    export DerivativeOperator
    export HamiltonOperator
    export HamiltonOperatorFreeParticle
    export HamiltonOperatorMagneticField
    export LaplaceOperator
    export QuantumState
    export ScalarOperator
    export SlaterDeterminant
    export VectorOperator
    
    export braket
    export charge_density
    export coulomb_operator
    export density_operator
    export electric_potential
    export exchange_operator
    export fock_matrix
    export gradient_operator
    export helmholtz_accuracy
    export poisson_accuracy
    export helmholtz_equation
    export hf_energy
    export ketbra
    export momentum_operator
    export nuclear_potential_harrison_approximation
    export normalize!
    export particle_in_box
    export position_operator
    export scf
    export vector_potential


    include("quantum_states.jl")
    include("operators.jl")
    include("utils.jl")
    include("electronic_structure.jl")
    include("solvers.jl")
    include("test-accuracy.jl")
end