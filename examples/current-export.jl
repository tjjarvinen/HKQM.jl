import HKQM
using HKQM: @u_str
using HKQM.HelmholtzKernel, HKQM.QuantumSystem

xml_attribute(s) = replace(string(s),'&'=>"&amp;",'<'=>"&lt;",'"'=>"&quot;")

"""
    export_current_vtr(path, grid; fields, metadata=(;))

Write selected nodal arrays or CurrentFields to a rectilinear VTK file.
Field names are keyword-like keys. Coordinates use bohr. A companion
metadata text file records the supplied labels and vector field scales.
"""
function export_current_vtr(path,grid;fields,metadata=(;))
    endswith(path,".vtr") || throw(ArgumentError("provide a .vtr file path"))
    dims = size(grid)
    extent = join(Iterators.flatten((0,n-1) for n in dims),' ')
    prepared = map(collect(pairs(fields))) do (name,value)
        if value isa CurrentField
            HKQM.QuantumSystem.check_grid(grid,value.grid)
            return name => map(Array,value.components)
        end
        size(value) == dims && eltype(value) <: Real ||
            throw(ArgumentError("invalid scalar field $name for grid shape $dims"))
        return name => (Array(value),)
    end
    coords = Tuple(grid.r) ./ HKQM.QuantumSystem.coulomb_scale(grid,eltype(grid.weights))
    open(path,"w") do io
        println(io,"<?xml version=\"1.0\"?>")
        println(io,"<VTKFile type=\"RectilinearGrid\" version=\"0.1\" byte_order=\"LittleEndian\">")
        println(io,"<RectilinearGrid WholeExtent=\"$extent\"><Piece Extent=\"$extent\"><PointData>")
        for (name,components) in prepared
            println(io,"<DataArray type=\"Float64\" Name=\"$(xml_attribute(name))\" ",
                       "NumberOfComponents=\"$(length(components))\" format=\"ascii\">")
            for i in eachindex(first(components))
                println(io,join((Float64(c[i]) for c in components),' '))
            end
            println(io,"</DataArray>")
        end
        println(io,"</PointData><CellData/><Coordinates>")
        for axis in coords
            println(io,"<DataArray type=\"Float64\" NumberOfComponents=\"1\" format=\"ascii\">",
                    join(Float64.(axis),' '),"</DataArray>")
        end
        println(io,"</Coordinates></Piece></RectilinearGrid></VTKFile>")
    end
    open(path * ".txt","w") do io
        println(io,"Coordinates = Cartesian x y z in bohr")
        println(io,"Point order = x fastest, then y, then z")
        println(io,"Vector component order = x y z")
        for (name,value) in pairs(fields)
            value isa CurrentField && println(io,name," scale = ",value.scale)
        end
        for (name,value) in pairs(metadata)
            println(io,name," = ",value)
        end
    end
    return path
end
