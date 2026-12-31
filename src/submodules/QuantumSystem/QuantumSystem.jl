module QuantumSystem
    using AtomsBase
    using ArgCheck
    using Distributed
    using KernelAbstractions
    import LinearAlgebra
    import LinearAlgebra: dot, ⋅
    using LinearAlgebra: mul!, Hermitian, eigen, svdvals, I, opnorm
    using PolynomialBases: GaussLegendre, interpolation_matrix
    using ..HelmholtzKernel: metric_dot, metric_action!, uses_diagonal_mass, tensor_scratch,
        contract_x!, contract_y!, contract_z!, contract_add!, solve_mass_axis!,
        element_ranges, kernel_calculation_type, green_load!, tail_factor, check_destination,
        check_backend, on_cpu, on_storage, sample_grid, coefficient_dot, device_blas, packed_y!
    import LinearAlgebra: cross, ×
    using LinearAlgebra: diag
    import LinearAlgebra: normalize!
    using LinearAlgebra: normalize!
    using Unitful
    using UnitfulAtomic
    import SpecialFunctions: erf
    using SpecialFunctions: erfc
    using QuadGK: quadgk
    import Libdl
    import Libxc
    import ForwardDiff
    using ..HelmholtzKernel
    import ..HelmholtzKernel: get_elementgrid
    using ..HelmholtzKernel: storage_type, tensor_scratch_count
    using ..HKQM: MiB, workspace_limit

    export AbstractOperator

    export DerivativeOperator
    export HamiltonOperator
    export HamiltonOperatorFreeParticle
    export MagneticHamiltonian, uniform_vector_potential
    export ATOMIC_MAGNETIC_FIELD, ATOMIC_CURRENT, ATOMIC_VECTOR_POTENTIAL
    export MagneticResponse, magnetic_response, uniform_magnetic_response, cartesian_magnetic_response
    export current_response, magnetizability, response_states, response_energy
    export CurrentField, current_density, combine_currents, current_magnitude, current_divergence
    export current_continuity, orbital_magnetic_moment, azimuthal_current, split_circulation, current_flux
    export HamiltonOperatorMagneticField
    export LaplaceOperator
    export LocalPotential, LocalPotentialWorkspace, apply_potential!, kinetic_expectation
    export projected_product, fock_operator, hf_energy_components
    export LibxcLibrary
    export XCFunctional, xc_metadata, evaluate_xc, xc_density, xc_energy, xc_operator
    export dft, DFTResult, dft_energy_components, kohn_sham_operator
    export RHFResult, rhf, rhf_accuracy
    export EigensolveResult, eigensolve, orthonormalize!
    export QuantumState
    export ScalarField, ScalarOperator, VectorField, get_values, get_elementgrid
    export PoissonOperator, HelmholtzOperator, gradient, divergence, curl
    export get_states, orbital_energies, electronic_energy, total_energy, isconverged, solver_result
    export expectation, electron_density, estimate_memory, estimate_execution_bytes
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
    export NuclearModel, resolve_radial, radial_energy, Harrison, Gygi, GaussianNucleus, NuclearPotential, GaussianSource
    export gaussian_charge_density, gygi_orbital, local_fields
    export nuclear_repulsion, electronic_configuration, electronic_structure, IsolatedResult
    export CartesianGaussian, gaussian_orbitals
    export normalize!
    export particle_in_box
    export position_operator
    export scf
    export vector_potential


    include("quantum_states.jl")
    include("operators.jl")
    include("galerkin-operators.jl")
    include("fields.jl")
    include("utils.jl")
    include("electronic_structure.jl")
    include("xc-library.jl")
    include("xc-functional.jl")
    include("xc-galerkin.jl")
    include("magnetic-operator.jl")
    include("solvers.jl")
    include("restricted-hf.jl")
    include("rhf-solver.jl")
    include("current-fields.jl")
    include("test-accuracy.jl")
    include("nuclear-fields.jl")
    include("isolated-systems.jl")
    include("results.jl")
    include("magnetic-response.jl")
    include("memory-estimate.jl")
end