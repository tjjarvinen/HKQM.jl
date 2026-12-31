# Load your preferred Makie backend before running this example.
import HKQM

function plot_ring_current(j;kwargs...)
    return HKQM.plot_current(j;mode=:arrows,plane=:xy,position=0,kwargs...)
end
