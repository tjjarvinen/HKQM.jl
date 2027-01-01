using Documenter
using HKQM

makedocs(
    sitename = "HKQM",
    format = Documenter.HTML(edit_link="master"),
    pages = [
        "Introduction" => "index.md",
        "Getting started" => "guide.md",
        "Electronic structure" => "electronic-structure.md",
        "Magnetic currents" => [
            "Current and response" => "magnetic-calculations.md",
            "Six-center Gaussian ring" => "magnetic-ring.md",
        ],
        "Visualization" => "visualization.md",
        "Numerical settings" => "numerical-settings.md",
        "Theory" => [
            "Green's functions" => "theory.md",
            "Galerkin discretization" => "galerkin-kernels.md",
            "Constructing Gaussian factors" => "kernel-integration.md",
            "Electronic structure" => "electronic-theory.md",
            "Magnetic response" => "magnetic-theory.md",
        ],
    ],
)

deploydocs(repo="github.com/tjjarvinen/HKQM.jl.git", devbranch="master")
