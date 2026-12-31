import HKQM

# Compatibility wrapper for milestone 7 scripts. The new exporter writes
# binary point data and a machine-readable .vtr.toml companion.
export_current_vtr(path,grid;kwargs...) = HKQM.export_vtk(path;grid,kwargs...)
