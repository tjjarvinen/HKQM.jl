# Visualization

Continue with the 33³ `ring` result from the
[six-center ring tutorial](magnetic-ring.md). Check the response before
plotting or exporting it. Compute the current and density once for reuse.

```julia
using HKQM: export_vtk, @u_str, UnitfulAtomic
using HKQM.QuantumSystem

ring.residual_check || error("The ring response did not pass the residual check")
current = current_response(ring.response)
density = electron_density(ring.ref)
```

## Plot the current in the xy plane

Load a Makie backend alongside HKQM. This example uses CairoMakie for a
headless image. GLMakie and WGLMakie also support interactive views.
[Plotting environment setup](https://github.com/tjjarvinen/HKQM.jl/tree/master/examples)

```julia
using CairoMakie
using HKQM: plot_current, plot_scalar_field, plot_wave_function

figure, axis, arrows = plot_current(
    current;
    plane=:xy,
    position=0u"bohr",
    circulation=:signed,
    circulation_axis=(0, 0, 1),
)
save("current.png", figure)
```

Arrow color shows signed azimuthal response. Use `centers` or `system` to
overlay the model geometry. Slice selection uses the nearest node and reports
its coordinate. Adjust `stride` to change arrow sampling.

Use the same reference for a density slice.

```julia
plot_scalar_field(density; plane=:xy, position=0u"bohr")
```

For the spatial shape of a single occupied orbital, plot an isosurface
of its real component.

```julia
orbital = first(get_states(ring.ref))
plot_wave_function(orbital; mode=:isosurface, component=:real)
```

## Export to ParaView

VTK export is available with the base package. Give each field a name
so you can select it in ParaView.

```julia
export_vtk("fields.vtr"; fields=(; density, response=current))
```

The file contains all original nodes in a binary rectilinear grid.
The companion `.vtr.toml` records the coordinate and field scales in
native and SI units, the field direction and x/y/z component order.
Complex scalars export as paired real and imaginary arrays. Multiply
the raw arrays by their recorded SI scales before comparing physical
magnitudes with other data sources.

Open the `.vtr` file and apply **Slice** at z=0. For arrows choose
**Glyph** with `response` as its orientation array. For streamlines use
**Stream Tracer** on the rectilinear dataset and provide seeds near the
ring. These views interpolate nodal data for display. Use
[HKQM face quadrature](magnetic-calculations.md#Integrate-through-the-ring-cut)
for quantitative currents.
