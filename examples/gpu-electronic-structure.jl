# %% [markdown]
# # Run the same H₂ calculation on a GPU
#
# Reuse the geometry, nuclear model and convergence settings from the H₂
# example. The device array type places the grid factors and orbital
# coefficients on the selected GPU.

# %%
include("electronic-structure.jl")

function gpu_hydrogen(array_type; functional=:b3lyp, xc_library=nothing)
    array_type === Array && throw(ArgumentError("choose a device array type"))
    return hydrogen_molecule(; array_type, functional, xc_library)
end

# %% [markdown]
# ## Choose where to evaluate exchange–correlation
#
# Staged XC transfers density batches to CPU Libxc and copies its
# derivatives back to the device. Both SCF solves still use device arrays.
# This setup is useful when a device build of Libxc is unavailable.
#
# For native XC, pass a compatible `LibxcLibrary` and its runtime
# synchronization callback as `xc_library` to `gpu_hydrogen`. The
# example README shows the HIP setup.

# %%
function staged_gpu_hydrogen(array_type)
    functional = XCFunctional(:b3lyp; mode=:staged)
    try
        return gpu_hydrogen(array_type; functional)
    finally
        close(functional)
    end
end

# %% [markdown]
# ## Select a backend on the command line
#
# Use `--amdgpu --staged-xc` for AMD or `--cuda --staged-xc` for NVIDIA.
# Disable scalar indexing so accidental per-element host access shows up
# immediately. Import the vendor package only when the example is run.

# %%
if abspath(PROGRAM_FILE) == @__FILE__
    "--staged-xc" in ARGS ||
        error("select --staged-xc or call gpu_hydrogen with a native xc_library")

    if "--amdgpu" in ARGS
        import AMDGPU
        AMDGPU.functional() || error("AMDGPU cannot access a functional device")
        AMDGPU.allowscalar(false)
        storage = AMDGPU.ROCArray
    elseif "--cuda" in ARGS
        import CUDA
        CUDA.functional() || error("CUDA cannot access a functional device")
        CUDA.allowscalar(false)
        storage = CUDA.CuArray
    else
        error("select --amdgpu or --cuda")
    end

    staged_gpu_hydrogen(storage)
end
