"""Check the rectilinear layout and field orientation of a magnetic ring export."""
from itertools import product
from math import hypot, isclose, isfinite
from pathlib import Path
from sys import argv
from xml.etree import ElementTree


def validate(path):
    root = ElementTree.parse(path).getroot()
    assert root.get("type") == "RectilinearGrid"
    grid = root.find("./RectilinearGrid")
    piece = grid.find("./Piece")
    axes = [list(map(float, c.text.split())) for c in piece.findall("./Coordinates/DataArray")]
    assert len(axes) == 3
    assert all(all(a < b for a, b in zip(axis, axis[1:])) for axis in axes)
    extent = " ".join(f"0 {len(a)-1}" for a in axes)
    assert grid.get("WholeExtent") == piece.get("Extent") == extent
    nx, ny, nz = map(len, axes)
    fields = {}
    for array in piece.findall("./PointData/DataArray"):
        components = int(array.get("NumberOfComponents"))
        values = list(map(float, array.text.split()))
        assert len(values) == nx * ny * nz * components
        assert all(map(isfinite, values))
        fields[array.get("Name")] = values

    axis_x, axis_y, _ = axes
    total = fields["response_Bz"]
    para = fields["paramagnetic_Bz"]
    dia = fields["diamagnetic_Bz"]
    azimuthal = fields["azimuthal_Bz"]
    assert all(isclose(j, p + a, abs_tol=1e-12) for j, p, a in zip(total, para, dia))
    for k, j, i in product(range(nz), range(ny), range(nx)):
        row = i + nx * (j + ny * k)
        x, y = axis_x[i], axis_y[j]
        radius = hypot(x, y)
        if radius == 0:
            assert azimuthal[row] == 0
        else:
            jx, jy = total[3 * row : 3 * row + 2]
            expected = (x * jy - y * jx) / radius
            assert isclose(azimuthal[row], expected, rel_tol=1e-9, abs_tol=1e-12)
    metadata = Path(str(path) + ".txt").read_text()
    assert "Cartesian x y z in bohr" in metadata and "Vector component order = x y z" in metadata
    assert "direction = (0.0, 0.0, 1.0)" in metadata
    print(f"{Path(path).name}: {nx} × {ny} × {nz}, {len(fields)} finite fields, "
          "matching Cartesian circulation and para/dia sum")


if __name__ == "__main__":
    for filename in argv[1:]:
        validate(filename)
