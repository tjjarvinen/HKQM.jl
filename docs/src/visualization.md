# Visualization

Continue with the residual-checked `current` and `bound_state` from
[Magnetic calculations](@ref), or use compatible fields from your own
calculation.

```julia
density = electron_density(bound_state)
orbital = only(get_states(bound_state))
```

## Plot with Makie

Add CairoMakie with `Pkg.add("CairoMakie")` in your project for headless
figures. To display interactive figures in a desktop session, you can
use GLMakie instead. Loading the backend activates HKQM's Makie extension.

```julia
using CairoMakie
using HKQM: plot_current, plot_scalar_field, plot_wave_function

figure, axis, arrows = plot_current(
    current; plane=:xy, position=0u"bohr", circulation=:signed,
    circulation_axis=(0, 0, 1),
)
save("current.png", figure)

plot_scalar_field(density; plane=:xy, position=0u"bohr")
plot_wave_function(orbital; mode=:isosurface, component=:real)
```

Arrow color represents signed azimuthal current. Add `system` or
`centers` to overlay geometry. The slice uses the nearest grid node and
reports its coordinate. Adjust `stride` to change arrow sampling.

## Export to ParaView

```julia
using HKQM: export_vtk
export_vtk("fields.vtr"; fields=(; density, response=current))
```

The rectilinear grid stores the original nodes. The companion
`.vtr.toml` describes coordinate and field scales in native and SI units,
the field direction when available, and Cartesian component order.
Complex scalars export as real and imaginary arrays. Apply the recorded
SI scales before comparing physical magnitudes with other datasets.

In ParaView, use **Slice** at z = 0 and **Glyph** with the response array as
its orientation, or use **Stream Tracer** on the rectilinear dataset.
These views interpolate data for display. Use the
[face quadrature](@ref "Resolve and integrate the current") for quantitative
flux.
