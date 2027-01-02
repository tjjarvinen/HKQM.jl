# Collection of all AbstractTypes

## Elements and Grids
abstract type AbstractElement{Dims} end
abstract type AbstractElementArray{T,N} <: AbstractArray{T,N} end
"""
Abstract array of coordinates for the top-level finite-element interfaces.
"""
abstract type AbstractElementGrid{T,N} <: AbstractArray{T,N} end
abstract type AbstractElementGridSymmetricBox{T} <: AbstractElementGrid{SVector{3,T}, 6} end

## Tensor types
abstract type AbtractTransformationTensor{T,N} <: AbstractArray{T, N} end

## These are for Poisson/Helmholz equations

# These are old form and deprecated
abstract type AbstractCoulombTransformation <: AbtractTransformationTensor{Float64, 5} end

# These are new
"""
    AbstractHelmholtzTensor <: AbtractTransformationTensor{5}

These types create tensors that are needed to solve Poisson/Helmholz equation.
"""
abstract type AbstractHelmholtzTensor <: AbstractCoulombTransformation end
"""
Base type for the top-level single-range Helmholtz transformation tensors.
"""
abstract type AbstractHelmholtzTensorSingle <: AbstractHelmholtzTensor end


abstract type AbstractDerivativeTensor <: AbtractTransformationTensor{Float64,2} end

## Nuclear Potentials
abstract type AbstractNuclearPotential{T} <: AbtractTransformationTensor{T,3} end
abstract type AbstractNuclearPotentialSingle{T} <: AbstractNuclearPotential{T} end
abstract type AbstractNuclearPotentialCombination{T} <: AbstractNuclearPotential{T} end

## State
"""
Base type for top-level quantum states with six-index element-local data.
"""
abstract type AbstractQuantumState{T} <: AbstractArray{T,6} end


## Operators
"""
Base type for top-level operators, parameterized by the number of components.
"""
abstract type AbstractOperator{N} end
abstract type AbstractScalarOperator <: AbstractOperator{1} end
abstract type AbstractVectorOperator <: AbstractOperator{3} end
abstract type AbstractCompositeOperator{N} <: AbstractOperator{N} end
abstract type AbstractHamiltonOperator <: AbstractOperator{1} end