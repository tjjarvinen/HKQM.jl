push!(LOAD_PATH, "../src/")
using Documenter
using HKQM

DocMeta.setdocmeta!(HKQM, :DocTestSetup, :(using HKQM); recursive=true)

makedocs(
    sitename = "HKQM",
    format = Documenter.HTML(),
    #modules = [HKQM],
    pages = [
        "Home" => "index.md",
        "Modern API and migration" => "milestone8-api.md",
        "Milestone 8 Results" => "milestone8-results.md",
        "Guide" => "guide.md",
        "Changing Data Types" => "different-variables.md",
        "Theory" => "theory.md",
        "Accuracy Tests" => "accuracy.md",
        "Galerkin Green's Functions" => "galerkin-kernels.md",
        "Milestone 1 Results" => "milestone1-results.md",
        "Isolated Bound States" => "bound-states.md",
        "Milestone 2 Results" => "milestone2-results.md",
        "Restricted Hartree–Fock" => "hartree-fock.md",
        "Milestone 3 Results" => "milestone3-results.md",
        "Isolated Electronic Structure" => "isolated-systems.md",
        "Milestone 4 Results" => "milestone4-results.md",
        "Restricted Density Functional Theory" => "density-functional-theory.md",
        "Milestone 5 Results" => "milestone5-results.md",
        "GPU Electronic Structure" => "gpu-electronic-structure.md",
        "Milestone 6 Results" => "milestone6-results.md",
        "Magnetic Calculations" => "magnetic-calculations.md",
        "Milestone 7 Results" => "milestone7-results.md",
        "Visualization and Export" => "visualization.md",
        "Toroidal and Poloidal Currents" => "toroidal-poloidal.md"
    ]
)

# Documenter can also automatically deploy documentation to gh-pages.
# See "Hosting Documentation" and deploydocs() in the Documenter manual
# for more information.
deploydocs(
    repo = "github.com/tjjarvinen/HKQM.jl.git"
)
