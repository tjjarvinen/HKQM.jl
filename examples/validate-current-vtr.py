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
    print(f"{Path(path).name}: {shape}, {len(fields)} finite point arrays.")


if __name__ == "__main__":
    for filename in argv[1:]:
        validate(filename)
