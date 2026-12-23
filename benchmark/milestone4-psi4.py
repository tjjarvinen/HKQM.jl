"""Independent, fixed-geometry point-Coulomb references (Python 3.11+ and Psi4)."""
import argparse
from contextlib import chdir
import json
from pathlib import Path
import tempfile
import tomllib

import numpy as np


# Recipes match HKQM's canonical Libxc selections. Psi4's SVWN is VWN-RPA.
DFT_METHODS = {
    "lda": (("lda_x", "lda_c_vwn"), {
        "name": "Slater-VWN5", "x_functionals": {"LDA_X": {}},
        "c_functionals": {"LDA_C_VWN": {}},
    }),
    "pbe": (("gga_x_pbe", "gga_c_pbe"), "PBE"),
    "pbe0": (("hyb_gga_xc_pbeh",), "PBE0"),
    "b3lyp": (("hyb_gga_xc_b3lyp",), "B3LYP"),
    "blyp": (("gga_x_b88", "gga_c_lyp"), "BLYP"),
    "kt2": (("gga_xc_kt2",), "KT2"),
}


def probe_points(system):
    for index, (z, center) in enumerate(zip(system["Z"], system["coordinates"]), 1):
        for axis in (0, 2):
            for radius in (0.117, 0.53, 1.37, 2.71, 4.13):
                point = list(center)
                point[axis] += radius / z
                yield index, axis + 1, radius, point


def reference(psi4, system, basis, options, method="hf"):
    electrons = sum(system["Z"]) - system["charge"]
    one = electrons == 1
    if method != "hf" and (electrons <= 0 or electrons % 2):
        raise ValueError("Restricted DFT requires a positive even electron count")
    geometry = [f'{system["charge"]} {2 if one else 1}', "units bohr",
                "symmetry c1", "no_com", "no_reorient"]
    geometry += [" ".join(map(str, (symbol, *r))) for symbol, r in
                 zip(system["symbols"], system["coordinates"])]
    mol = psi4.geometry("\n".join(geometry))
    actual = np.asarray(mol.geometry())
    if not np.allclose(actual, system["coordinates"], rtol=0, atol=1e-12):
        raise ValueError(f"Geometry differs: {actual}")

    psi4.set_options(dict(options, basis=basis, reference="uhf" if one else "rhf"))
    ids, functional = DFT_METHODS.get(method, ((), None))
    functional_options = {} if functional is None else {"dft_functional": functional}
    total, wfn = psi4.energy("scf", molecule=mol, return_wfn=True, **functional_options)
    semilocal = 0.0 if functional is None else wfn.variable("DFT XC ENERGY")
    fraction = (0.0 if one else 1.0) if functional is None else wfn.functional().x_alpha()
    repulsion = mol.nuclear_repulsion_energy()
    ao = wfn.basisset()
    mints = psi4.core.MintsHelper(ao)
    ca = wfn.Ca_subset("AO", "OCC")
    coeff = ca.np
    da = coeff @ coeff.T
    occupation = 1 if one else 2
    kinetic = occupation*np.sum(da*mints.ao_kinetic().np)
    attraction = occupation*np.sum(da*mints.ao_potential().np)
    hartree = exchange = 0.0
    if not one:
        jk = psi4.core.JK.build(ao, jk_type="DIRECT")
        jk.initialize()
        jk.C_left_add(ca)
        jk.compute()
        hartree = 2*np.sum(da*jk.J()[0].np)
        exchange = -np.sum(da*jk.K()[0].np)
        jk.finalize()
    scaled_exchange = fraction * exchange
    error = total - (kinetic + attraction + hartree + semilocal + scaled_exchange + repulsion)
    if abs(error) > 2e-8:
        raise ValueError(f"Energy component closure error: {error}")

    def density(r):
        return float(occupation*np.sum((ao.compute_phi(*r) @ coeff)**2))

    probes = []
    step = 1e-4
    for atom, axis, zr, point in probe_points(system):
        gradient = [(density(np.asarray(point)+step*direction) -
                     density(np.asarray(point)-step*direction))/(2*step)
                    for direction in np.eye(3)]
        probes.append(dict(atom=atom, axis=axis, zr=zr, coordinates_bohr=point,
                           density=density(point), density_gradient=gradient))

    return dict(status="converged", method=("UHF (one electron)" if one else "RHF") if functional is None else "RKS",
                occupied_count=coeff.shape[1], electrons=electrons, E_total=total,
                E_nn=repulsion, E_el=total-repulsion, basis_size=wfn.nso(),
                occupied_energies=wfn.epsilon_a_subset("AO", "OCC").np.tolist(),
                kinetic=kinetic, nuclear_attraction=attraction, hartree=hartree,
                exchange=scaled_exchange, unscaled_exchange=exchange, semilocal_xc=semilocal,
                exact_exchange=fraction, functional_identifiers=ids,
                density_probes=probes, component_error=error)


def main():
    location = Path(__file__).parent / "milestone4-results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", nargs="+")
    parser.add_argument("--basis", nargs="+", default=["cc-pVTZ", "cc-pVQZ", "cc-pV5Z"])
    parser.add_argument("--method", nargs="+", choices=["hf", *DFT_METHODS], default=["hf"])
    parser.add_argument("--xc-radial", type=int, default=99)
    parser.add_argument("--xc-angular", type=int, default=590)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    with (location/"systems.toml").open("rb") as stream:
        systems = tomllib.load(stream)
    options = dict(scf_type="direct", scf__df_scf_guess=False, ints_tolerance=1e-12,
                   e_convergence=1e-11, d_convergence=1e-10, maxiter=150,
                   fail_on_maxiter=True)
    dft_run = any(method != "hf" for method in args.method)
    if dft_run and args.output is None:
        parser.error("--output is required for DFT references")
    output = (args.output or location/"psi4.jsonl").resolve()
    with tempfile.TemporaryDirectory(prefix="hkqm-psi4-") as scratch, chdir(scratch):
        import psi4

        psi4.set_num_threads(1)
        psi4.set_memory("1 GB")
        psi4.core.IOManager.shared_object().set_default_path(scratch)
        psi4.set_output_file(str(Path(scratch)/"psi4.log"), False)
        with output.open("w") as stream:
            for method in args.method:
                controls = dict(options)
                if method != "hf":
                    controls.update(dft_radial_points=args.xc_radial,
                                    dft_spherical_points=args.xc_angular, dft_pruning_scheme="none")
                names = args.systems or [name for name, system in systems.items()
                                         if method == "hf" or (sum(system["Z"])-system["charge"]) % 2 == 0]
                for name in names:
                    last = None
                    for basis in args.basis:
                        system = systems[name]
                        id = (f"psi4-{name}-{basis}" if method == "hf" else
                              f"psi4-{name}-{method}-{basis}-{args.xc_radial}x{args.xc_angular}")
                        row = dict(id=id, system_id=name, basis=basis, model="point Coulomb",
                                   options=controls, threads=1, functional=method,
                                   vwn_variant={"lda": "VWN5", "b3lyp": "VWN-RPA"}.get(method),
                                   psi4_version=psi4.__version__, geometry=system)
                        try:
                            row.update(reference(psi4, system, basis, controls, method))
                            row["successive_delta"] = None if last is None else row["E_total"]-last
                            last = row["E_total"]
                        except Exception as exc:
                            row.update(status="failed", failure_reason=str(exc), E_total=None)
                        finally:
                            psi4.core.clean()
                            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")
                            stream.flush()
                            print(row["id"], row["status"], row["E_total"], flush=True)



if __name__ == "__main__":
    main()
