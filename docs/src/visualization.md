# Scientific visualization and export

Load a Makie backend with HKQM to enable plotting. The extension supports
desktop GLMakie, notebook/browser WGLMakie and static CairoMakie. Export and
scientific calculations work in a base installation.

```julia
using CairoMakie, LinearAlgebra
using HKQM: plot_grid, plot_wave_function, plot_scalar_field,
            plot_vector_field, plot_current, plot_current!, export_vtk
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using Unitful, UnitfulAtomic

grid = ElementGridSymmetricBox(8u"bohr"; nelements=2, npoints=5)
psi = QuantumState(grid, (x,y,z) -> complex(x,y)*exp(-(x*x+y*y+z*z)/4))
rho = electron_density(LinearAlgebra.normalize(psi))
plot_grid(grid; plane=:xz, position=0u"bohr")
plot_wave_function(psi; mode=:isosurface, component=:real)
plot_wave_function(psi; plane=:xy, component=:phase, colormap=:hsv)
plot_scalar_field(rho; mode=:contour, levels=6)
plot_vector_field(gradient(rho); mode=:arrows, dimension=3)
```

Allocating
functions return `fig, ax, plot`. Their bang forms take an existing Makie
axis and return a plot handle. Pass `figure=(;size=(800,600))` and
`axis=(;xlabel="Position")` for layout, and pass Makie attributes such as
`colormap`, `colorrange`, `linewidth` or `color` for styling the
primary plot. Use `:real`, `:imag`, `:magnitude`,
`:magnitude_squared` or `:phase` for complex scalar data.

Slices use actual nonuniform Lobatto nodal coordinates. `position` selects
the closest node along the omitted axis within the plotted coordinate
extent. The axis title reports the actual location. Omitting `position`
uses the midpoint. Pass `index` to select a node directly. Streamlines
interpolate component values linearly on the sampled rectilinear coordinates.
Isosurfaces interpolate inside each sampled cell and place their vertices
in physical coordinates. Both are display approximations. They leave the
finite-element data and integration surfaces intact.

```julia
j = current_response(response; orbital=[1,2])
fig, ax, p = plot_current(j; mode=:arrows, plane=:xy, position=0u"bohr",
                           circulation=:signed, circulation_axis=(0,0,1))
plot_current!(ax, current_response(response; orbital=1); color=:black, stride=4)
plot_current(response; mode=:streamlines, component=:paramagnetic)
plot_current(j; mode=:arrows, dimension=3, scale=:direction)
```

A response or finite-field result is converted to the requested current
contribution before plotting. Select `circulation=:signed`, `:diatropic`
or `:paratropic` for signed arrow coloring or sign selection. Supply
`circulation_axis` when the field lacks a recorded perturbation direction.
`center` uses numeric bohr or equivalent Unitful lengths. Optional
`system` or `centers` overlays mark atomic positions or Gaussian centers
(projected into the plane for slices). Numeric explicit centers are in bohr.
Use `background=field` for a full-resolution scalar backdrop in a vector
slice. Glyphs are magnitude-scaled by default. `scale=:direction`
normalizes nonzero vectors. `glyphscale` controls glyph length. `stride`
chooses display sampling, and omitting it enables automatic decimation.
Change the figure size independently. Device fields are sampled on their
backend before the selected samples are copied to the host.

## ParaView

```julia
file = export_vtk("fields.vtr"; fields=(; rho, psi, current=j,
                   circulation=azimuthal_current(j,(0,0,1))))
```

WriteVTK writes a binary rectilinear `.vtr` containing all original grid
points in x-fastest order. Use `compress=false` for uncompressed binary.
The returned filename is the actual VTK path. The companion
`.vtr.toml` records native coordinate units, xyz component order and
the physical scale of each coefficient in native and SI units. Complex
scalars appear as paired arrays suffixed `_real` and `_imag`. Current
fields retain the recorded response/finite-field type, direction, scale,
orbital selection and decomposition. Raw arrays can be exported alongside
typed fields or by passing `grid` explicitly. Fields and arrays must share
the same geometry and nodal layout. Export copies device values to the host.

Open the `.vtr` in ParaView and apply **Slice** for a cross section,
**Glyph** with the named vector field as its orientation array, or
**Stream Tracer** for streamlines. Use the TOML scales when comparing
physical values. ParaView interpolates the nodal samples for display.
Use HKQM's trace quadrature for face fluxes and its metric for integrals.

## Reproduce the smoke checks

```sh
julia --project examples/visualization-smoke.jl /tmp/hkqm-demo.vtr
python3 examples/validate-current-vtr.py /tmp/hkqm-demo.vtr
```

The example creates a 65 × 65 × 65 nonuniform Lobatto grid, an asymmetric
analytic scalar, a complex state and a rotational Gaussian current. In an
environment with HKQM and the desired backend, run the optional checks.

```sh
julia --project=/tmp/hkqm-plot test/test-milestone8-makie.jl
julia --project=/tmp/hkqm-plot test/test-milestone8-makie.jl --glmakie
julia --project=/tmp/hkqm-plot test/test-milestone8-makie.jl --wglmakie
```

GLMakie needs a working display. Open the WGLMakie HTML output in a browser
for an interactive view. `HKQM_VISUAL_TEST_OUTPUT` selects the output
directory. The independent Python reader verifies binary arrays and scales
against the analytic fixture. With the optional Python `vtk` package
installed, add `--vtk` to cross-check the arrays and exercise the VTK
Slice, Glyph and Stream Tracer filters.
