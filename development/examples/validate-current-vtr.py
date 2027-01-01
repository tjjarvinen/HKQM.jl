"""Independently read binary WriteVTK output and check the HKQM field layout."""
from itertools import product
from math import exp, hypot, isclose, isfinite
from pathlib import Path
import struct
from sys import argv
import tomllib
from xml.etree import ElementTree
import zlib


TYPES = {
    "Float32": "f", "Float64": "d", "Int8": "b", "UInt8": "B",
    "Int16": "h", "UInt16": "H", "Int32": "i", "UInt32": "I",
    "Int64": "q", "UInt64": "Q",
}


def read_rectilinear(path):
    data = Path(path).read_bytes()
    marker = data.find(b"<AppendedData")
    if marker >= 0:
        start = data.index(b"_", data.index(b">", marker)) + 1
        root = ElementTree.fromstring(data[:marker] + b"</VTKFile>")
    else:
        root = ElementTree.fromstring(data)
    assert root.get("type") == "RectilinearGrid"
    endian = "<" if root.get("byte_order") == "LittleEndian" else ">"
    header = struct.Struct(endian + TYPES[root.get("header_type", "UInt32")])
    compressed = root.get("compressor") == "vtkZLibDataCompressor"

    def array(node):
        if node.get("format") == "ascii":
            return list(map(float, node.text.split()))
        assert node.get("format") == "appended"
        offset = start + int(node.get("offset"))
        count = header.unpack_from(data, offset)[0]
        if compressed:
            length_offset = offset + 3 * header.size
            lengths = [header.unpack_from(data, length_offset + header.size * i)[0]
                       for i in range(count)]
            at = length_offset + count * header.size
            blocks = []
            for n in lengths:
                blocks.append(zlib.decompress(data[at:at+n]))
                at += n
            contents = b"".join(blocks)
        else:
            at = offset + header.size
            contents = data[at:at+count]
        return [v for (v,) in struct.iter_unpack(endian + TYPES[node.get("type")], contents)]

    grid = root.find("./RectilinearGrid")
    piece = grid.find("./Piece")
    axes = [array(c) for c in piece.findall("./Coordinates/DataArray")]
    assert len(axes) == 3
    assert all(all(a < b for a, b in zip(axis, axis[1:])) for axis in axes)
    extent = " ".join(f"0 {len(a)-1}" for a in axes)
    assert grid.get("WholeExtent") == piece.get("Extent") == extent
    nx, ny, nz = map(len, axes)
    fields = {}
    for item in piece.findall("./PointData/DataArray"):
        components = int(item.get("NumberOfComponents", "1"))
        values = array(item)
        assert len(values) == nx * ny * nz * components
        assert all(map(isfinite, values))
        fields[item.get("Name")] = values
    return axes, fields


def validate_fixture(axes, fields, info):
    assert info["shape"] == [65, 65, 65]
    assert info["metadata"]["fixture"] == "manufactured"
    assert info["coordinate_scale"]["unit"] in ("bohr", "a₀")
    assert isclose(info["coordinate_scale"]["si_value"], 5.29177210903e-11, rel_tol=1e-8)
    assert info["fields"]["current"]["orbitals"] == [1, 3]
    assert info["fields"]["current"]["direction"] == [0, 0, 1]
    assert info["fields"]["current"]["kind"] == "response"
    assert info["fields"]["current"]["scale"]["si_value"] > 0
    assert info["fields"]["state"]["arrays"] == ["state_real", "state_imag"]
    for axis, radius in zip(axes, (4, 5, 3)):
        assert len(axis) == 65 and axis[0] == -radius and axis[-1] == radius
        assert not isclose(axis[1] - axis[0], axis[2] - axis[1])
    for row, (z, y, x) in enumerate(product(*reversed(axes))):
        assert isclose(fields["scalar"][row], x+2*y-3*z, abs_tol=1e-13)
        assert isclose(fields["state_real"][row], x-2*y, abs_tol=1e-13)
        assert isclose(fields["state_imag"][row], 3*z+y, abs_tol=1e-13)
        factor = exp(-(x*x+2*y*y+3*z*z)/8)
        actual = fields["current"][3*row:3*row+3]
        assert all(isclose(a, b*factor, rel_tol=1e-12, abs_tol=1e-15)
                   for a, b in zip(actual, (-y, x, z/4)))
        scale = info["fields"]["current"]["scale"]["value"]
        assert isclose(fields["circulation"][row], hypot(x, y)*factor*scale, abs_tol=1e-14)
    print("Manufactured scalar, complex state, xyz current, circulation and metadata agree.")


def validate_ring(axes, fields, info):
    current = fields["response_Bz"]
    para = fields["paramagnetic_Bz"]
    dia = fields["diamagnetic_Bz"]
    azimuthal = fields["azimuthal_Bz"]
    assert all(isclose(j, p+a, abs_tol=1e-12) for j, p, a in zip(current, para, dia))
    scale = info["fields"]["response_Bz"]["scale"]["value"]
    assert info["fields"]["response_Bz"]["direction"] == [0, 0, 1]
    for row, (_, y, x) in enumerate(product(*reversed(axes))):
        radius = hypot(x, y)
        jx, jy = current[3*row:3*row+2]
        expected = 0 if radius == 0 else scale*(x*jy-y*jx)/radius
        assert isclose(azimuthal[row], expected, rel_tol=1e-9, abs_tol=1e-12)
    print("Cartesian circulation and paramagnetic/diamagnetic sum agree.")


def validate_gaussian_response(axes, fields, info):
    current = fields["response"]
    density = fields["density"]
    coord_scale = info["coordinate_scale"]["si_value"]
    response = info["fields"]["response"]
    assert info["point_order"] == "x fastest, then y, then z"
    assert response["kind"] == "response"
    assert response["direction"] == [0, 0, 1]
    assert response["occupation"] == 2
    assert isclose(coord_scale, 5.29177210903e-11, rel_tol=1e-8)
    assert isclose(response["parameter_scale"]["si_value"], 235051.7568, rel_tol=1e-8)
    # e²/(mₑ a₀²) is the scale of a derivative with respect to the atomic field.
    assert isclose(response["scale"]["si_value"], 1.0063047575e13, rel_tol=1e-8)
    density_scale = info["fields"]["density"]["scale"]["si_value"]
    assert isclose(density_scale, coord_scale ** -3, rel_tol=1e-12)
    assert all(any(not isclose(b-a, c-b, rel_tol=1e-8)
                   for a, b, c in zip(axis, axis[1:], axis[2:])) for axis in axes)

    def cut_index(axis, coordinate):
        return min(range(len(axis)), key=lambda i: abs(axis[i] - coordinate))

    nx, ny, _ = map(len, axes)

    def at(x, y, z):
        i, j, k = (cut_index(axis, c) for axis, c in zip(axes, (x, y, z)))
        row = i + nx * (j + ny * k)
        return density[row], current[3*row:3*row+3]

    # Check the orientation of the computed diatropic ring in the xy midplane.
    rho_x, (_, jy, jz_x) = at(2.2, 0, 0)
    rho_y, (jx, _, jz_y) = at(0, 2.2, 0)
    assert rho_x > 0 and rho_y > 0 and jx > 0 and jy < 0
    assert max(abs(jz_x), abs(jz_y)) < 1e-6 * max(abs(jx), abs(jy))
    print("Computed Gaussian ring midplane circulation, coordinate and SI scales agree.")


def validate(path):
    axes, fields = read_rectilinear(path)
    with open(str(path) + ".toml", "rb") as f:
        info = tomllib.load(f)
    shape = list(map(len, axes))
    assert shape == info["shape"]
    assert info["vector_order"] == ["x", "y", "z"]
    if info["metadata"].get("fixture") == "manufactured":
        validate_fixture(axes, fields, info)
    elif "response_Bz" in fields:
        validate_ring(axes, fields, info)
    elif "response" in fields and "density" in fields:
        validate_gaussian_response(axes, fields, info)
    print(f"{Path(path).name}: {shape}, {len(fields)} finite point arrays.")



def validate_with_vtk(path):
    """Cross-check the independent reader with VTK and run basic filters."""
    from vtkmodules.vtkCommonDataModel import vtkPlane
    from vtkmodules.vtkFiltersCore import vtkCutter, vtkGlyph3D
    from vtkmodules.vtkFiltersFlowPaths import vtkStreamTracer
    from vtkmodules.vtkFiltersSources import vtkArrowSource, vtkLineSource
    from vtkmodules.vtkIOXML import vtkXMLRectilinearGridReader

    axes, fields = read_rectilinear(path)
    reader = vtkXMLRectilinearGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    geo = reader.GetOutput()
    assert geo.GetDimensions() == tuple(map(len, axes))
    vtk_axes = (geo.GetXCoordinates(), geo.GetYCoordinates(), geo.GetZCoordinates())
    for axis, points in zip(axes, vtk_axes):
        assert axis == [points.GetValue(i) for i in range(len(axis))]
    for name, values in fields.items():
        field = geo.GetPointData().GetArray(name)
        assert field.GetNumberOfValues() == len(values)
        assert all(field.GetValue(i) == value for i, value in enumerate(values))

    field_name = next((name for name in ("current", "response", "response_Bz") if name in fields), None)
    if field_name is not None:
        geo.GetPointData().SetActiveVectors(field_name)
        plane = vtkPlane()
        plane.SetNormal(0, 0, 1)
        slice_filter = vtkCutter()
        slice_filter.SetInputData(geo)
        slice_filter.SetCutFunction(plane)
        slice_filter.Update()
        assert slice_filter.GetOutput().GetNumberOfPoints() > 0

        arrow = vtkArrowSource()
        glyph = vtkGlyph3D()
        glyph.SetInputConnection(slice_filter.GetOutputPort())
        glyph.SetSourceConnection(arrow.GetOutputPort())
        glyph.SetVectorModeToUseVector()
        glyph.SetScaleFactor(0.25)
        glyph.Update()
        assert glyph.GetOutput().GetNumberOfPoints() > 0

        seeds = vtkLineSource()
        seeds.SetPoint1(1, 0, 0)
        seeds.SetPoint2(2, 0, 0)
        seeds.SetResolution(3)
        tracer = vtkStreamTracer()
        tracer.SetInputData(geo)
        tracer.SetSourceConnection(seeds.GetOutputPort())
        tracer.SetMaximumPropagation(12)
        tracer.Update()
        assert tracer.GetOutput().GetNumberOfLines() > 0
    print("VTK reader agrees on coordinates, array shapes and all point values.")


if __name__ == "__main__":
    for filename in (v for v in argv[1:] if v != "--vtk"):
        validate(filename)
        if "--vtk" in argv:
            validate_with_vtk(filename)
