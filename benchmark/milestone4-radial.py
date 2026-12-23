"""Independent l=0 radial finite differences for the smooth hydrogen atom."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import __version__ as scipy_version
from scipy.linalg import eigh_tridiagonal
from scipy.special import erf


def solve(family, width, radius, spacing):
    # u(r)=r*ψ(r), u(0)=u(R)=0. The unweighted radial norm is ∫|u|² dr.
    r = np.arange(1, round(radius/spacing))*spacing
    x = r/width
    v = -erf(x)/r
    if family == "harrison":
        v -= (np.exp(-x*x)+16*np.exp(-4*x*x))/(3*width*np.sqrt(np.pi))
    diagonal = 1/spacing**2+v
    off_diagonal = np.full(len(r)-1, -0.5/spacing**2)
    return eigh_tridiagonal(diagonal, off_diagonal, eigvals_only=True,
                            select="i", select_range=(0, 0), tol=1e-12)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent/"milestone4-results"/"radial.csv")
    args = parser.parse_args()
    fields = ("id", "system_id", "family", "c_bohr", "radius_bohr", "coarse_spacing_bohr",
              "E_h", "E_h2", "E_h4", "richardson_h2", "richardson_h4", "uncertainty", "scipy_version")
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        for family in ("harrison", "gaussian"):
            for width in (.4, .26, .12):
                results = []
                for radius in (24., 36.):
                    values = [solve(family, width, radius, .005/2**level) for level in range(3)]
                    richardson = [(4*values[i+1]-values[i])/3 for i in range(2)]
                    extent_change = abs(richardson[-1]-results[-1]) if results else 0
                    uncertainty = max(extent_change, abs(richardson[1]-richardson[0]), 3e-10)
                    results.append(richardson[-1])
                    writer.writerow((f"radial-H-{family}-{width}-{int(radius)}", "H", family, width,
                                     radius, .005, *values, *richardson, uncertainty, scipy_version))


if __name__ == "__main__":
    main()
