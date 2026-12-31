# This is meant to be the new elements that could be later taken as an own module
module HelmholtzKernel

using LinearAlgebra
import AtomsBase
using KernelAbstractions
using PolynomialBases
using SpecialFunctions: erf, erfc
using StaticArrays
using TensorOperations
using Unitful
using UnitfulAtomic

export AuxiliaryGrid
export GreenWorkspace
export build_kernel_tensor_1d
export apply_helmholtz
export apply_poisson
export project_load!
export apply_helmholtz!
export apply_poisson!
export poisson_load!, helmholtz_load!, solve_poisson, solve_helmholtz
export apply_transformation
export convert_variable_type
export default_auxiliary_grid
export default_transformation_tensor
export derivative_x
export derivative_x!
export derivative_y
export derivative_y!
export derivative_z
export derivative_z!
export element_bounds
export element_size
export get_center
export get_derivative_matrix
export get_element
export get_elementgrid
export get_weight
export integrate
export generate_grid
export laplacian
export laplacian!

export AbstractElementGrid
export ConcreteTransformationTensor
export Element1D
export ElementGridArray
export ElementGridLegendre
export ElementGridLobatto
export ElementGridSymmetricBox
export ElementGridVectorLegendre
export ElementGridVectorLobatto
export ElementVector
export HelmholtzTensor
export PoissonTensor

struct KernelTensor1D{T,Q,A<:AbstractArray{T,3}}
    nodes::Vector{Q}
    weights::Vector{Q}
    Tmat::A
end

include("elements.jl")
include("greensfunctions.jl")
include("integrations.jl")
include("newkernels.jl")
include("utils.jl")
include("device.jl")
include("geensfunctions-new.jl")
include("automatic-grid.jl")


end