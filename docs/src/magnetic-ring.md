# Examples

Download one of the Julia files below into your own Julia project
directory. Install HKQM, Unitful and UnitfulAtomic as in
[Installation](@ref), plus any additional packages listed for that script.
From your project directory, run `julia --project=. poisson-helmholtz.jl`,
substituting the filename you downloaded.

| Script | Additional packages | Output and resources |
| --- | --- | --- |
| [Poisson and Helmholtz](https://raw.githubusercontent.com/tjjarvinen/HKQM.jl/master/examples/poisson-helmholtz.jl) | None | Maximum nodal and weighted relative errors against Gaussian references. Small CPU calculation. |
| [Restricted H₂](https://raw.githubusercontent.com/tjjarvinen/HKQM.jl/master/examples/electronic-structure.jl) | AtomsBase | RHF and B3LYP energies, residuals and integrated electron density. Small CPU calculation. |
| [Six-center Gaussian ring](https://raw.githubusercontent.com/tjjarvinen/HKQM.jl/master/examples/magnetic-ring.jl) | CairoMakie only for the optional plot | Converged reference, response residuals, flux, continuity and moment derivative. Allow several minutes and roughly 1.5 GiB process memory on a CPU. |
| [Staged GPU DFT](https://raw.githubusercontent.com/tjjarvinen/HKQM.jl/master/examples/gpu-electronic-structure.jl) | AtomsBase and one of AMDGPU, CUDA or oneAPI | H₂ B3LYP total energy and residual. Choose one backend block in the script. Requires a Float64-capable device and uses CPU Libxc for XC batches. |

## [Six-center Gaussian ring](@id gaussian-ring-example)

The model has six attractive Gaussian wells on a 2.2-bohr ring, six
electrons in three spatial orbitals and no explicit nuclei. The script
uses a 12-bohr box with 33³ nodes, exact mass and B3LYP. It computes
response along +z about the ring center. The flux through the y = 0
half-plane with +y normal, x from 0 to 6 bohr and z from −6 to 6 bohr,
is about −12.92 nA/T. The historical RHF comparison on the same grid
gave about −13.00 nA/T. These are pilot results for an external-potential
model. Continuity and spatial refinement remain relevant even after
the response residuals pass.

![Midplane B3LYP current response for the Gaussian ring](assets/gaussian-ring-b3lyp.png)

Arrows show the midplane response at z = 0, colored by signed azimuthal
current. Markers show the well centers. This exploratory view uses the
33³ pilot data. Use the script's face integration to obtain a flux.
See the [original milestone report](https://github.com/tjjarvinen/HKQM.jl/blob/master/development/reports/milestone9-results.md)
for recorded settings, grid comparisons and reproduction runs.
