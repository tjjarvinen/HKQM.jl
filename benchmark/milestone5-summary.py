"""Compare converged HKQM smooth-nucleus runs with conventional Psi4 references."""
import argparse
import csv
import json
from math import dist
from pathlib import Path
import tomllib


def density_deviations(run, reference):
    def key(probe):
        return probe["atom"], probe["axis"], probe["zr"]

    ref_probes = {key(probe): probe for probe in reference["density_probes"]}
    delta_rho, delta_gradient = [], []
    for probe in run.get("density_probes", []):
        target = ref_probes.get(key(probe))
        if target is None or dist(probe["coordinates_bohr"], target["coordinates_bohr"]) > 1e-12:
            continue
        delta_rho.append(abs(probe["density"]-target["density"]))
        delta_gradient.append(dist(probe["density_gradient"],target["density_gradient"]))
    return dict(max_abs_density_probe_delta=max(delta_rho, default=None),
                max_density_gradient_probe_delta=max(delta_gradient, default=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent/"milestone5-results")
    args = parser.parse_args()
    with (args.data/"runs.toml").open("rb") as stream:
        runs = tomllib.load(stream)["run"]
    references = {}
    basis_size = {"cc-pVTZ": 3, "cc-pVQZ": 4, "cc-pV5Z": 5}
    for path in (args.data/"psi4.jsonl", args.data/"psi4-extended.jsonl"):
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record["status"] != "converged":
                continue
            key = record["system_id"], record["functional"]
            if key not in references or basis_size[record["basis"]] > basis_size[references[key]["basis"]]:
                references[key] = record

    components = ["kinetic", "nuclear_attraction", "hartree", "semilocal_xc", "exchange"]
    fields = ["run", "status", "reference", "E_total", "reference_E_total",
              "delta_total", "abs_delta_total", "delta_electronic", "delta_homo"]
    fields.extend("delta_"+key for key in components)
    fields.extend(["max_abs_density_probe_delta", "max_density_gradient_probe_delta"])
    with (args.data/"comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for run in runs:
            reference = references.get((run["system_id"], run["functional_selector"]))
            row = dict(run=run["id"], status=run["status"], E_total=run.get("E_total"))
            if reference is not None:
                row.update(reference=reference["id"], reference_E_total=reference["E_total"])
                if run["converged"]:
                    delta = run["E_total"]-reference["E_total"]
                    row.update(delta_total=delta, abs_delta_total=abs(delta),
                               delta_electronic=run["E_el"]-reference["E_el"],
                               delta_homo=max(run["occupied_energies"])-max(reference["occupied_energies"]))
                    row.update(density_deviations(run, reference))
                    row.update({"delta_"+key: run["energy_components"][key]-reference[key]
                                for key in components if key in run["energy_components"]})
            writer.writerow(row)


if __name__ == "__main__":
    main()
