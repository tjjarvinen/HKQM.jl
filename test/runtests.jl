using Test
#using HKQM
using Logging
using ForwardDiff
using SpecialFunctions


disable_logging(Logging.Info)




#include("tests.jl")

#@testset "TensorOperations" begin
#    include("test-tensor-ops.jl")
#end

#include("nuclear-potential.jl")

include("test-new.jl")
include("test-quantumsystem.jl")

include("test-milestone1.jl")

include("test-milestone2-operators.jl")
include("test-milestone2-solver.jl")

include("test-milestone3.jl")

include("test-milestone4.jl")

include("test-milestone5.jl")
include("test-milestone6.jl")
include("test-milestone7.jl")
include("test-milestone8.jl")

if "--amdgpu" in ARGS || "--cuda" in ARGS
    include("test-milestone6-gpu.jl")
    include("test-milestone7-gpu.jl")
    include("test-milestone8-gpu.jl")
end
