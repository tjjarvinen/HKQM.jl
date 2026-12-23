"""Compare Milestone 4 runs to matched smooth and point-Coulomb references."""
import argparse
import csv
import json
import math
from pathlib import Path
import tomllib


def read_toml(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


def reference_data(folder):
    literature = read_toml(folder/"literature.toml")
    psi = {}
    with (folder/"psi4.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["status"] == "converged" and row["basis"] == "cc-pV5Z":
                psi[row["system_id"]] = row
    with (folder/"radial.csv").open(newline="") as stream:
        radial = {(row["family"], float(row["c_bohr"])): row for row in csv.DictReader(stream)
                  if float(row["radius_bohr"]) == 36}
    return literature, psi, radial


def references(run, literature, psi, radial):
    system = run["system_id"]
    family = run["family"]
    parameter = run["requested_parameter"]
    p4 = psi.get(system)
    point = smooth = None
    if p4:
        gap = p4["successive_delta"]
        point = (p4["E_total"], abs(gap) if gap is not None else math.inf, p4["id"])
    helfem = [r for r in literature["helfem"] if r["system_id"] == system]
    if helfem:
        source = literature["sources"]["helfem"]
        point = (helfem[0]["point_total"], source["total_uncertainty_hartree"], "HelFEM-point")
    if system == "H2":
        source = literature["sources"]["sundholm"]
        point = (source["point_total"], source["reporting_resolution_hartree"], "Sundholm-point")
    if "analytic_point_E" in run:
        point = (run["analytic_point_E"], 0., "hydrogenic-point")
    if "analytic_smooth_E" in run:
        smooth = (run["analytic_smooth_E"], 0., "Gygi-analytic-1s")
    if system == "H" and family != "gygi":
        match = radial.get((family, parameter))
        if match:
            smooth = (float(match["richardson_h4"]), float(match["uncertainty"]), match["id"])
    match = next((r for r in helfem if r["a"] == parameter), None) if family == "gygi" else None
    if match:
        smooth = (match["point_total"]+match["delta_total"],
                  literature["sources"]["helfem"]["total_uncertainty_hartree"],
                  "HelFEM-"+match["table"])
    return point, smooth, p4, match


def spatial_error(run, ref_probes, reference_prefix=""):
    groups = {"core": [], "valence": []}
    index = {(p["atom"], p["axis"], p["zr"]): p for p in ref_probes}
    for model in run.get("density_probes", ()):
        ref = index.get((model["atom"], model["axis"], model["zr"]))
        if ref and reference_prefix+"density" in ref:
            groups["core" if model["zr"] <= .53 else "valence"].append((model, ref))
    result = {}
    for region, pairs in groups.items():
        if not pairs:
            continue
        for key in ("density", "density_gradient"):
            lhs = [model[key] for model, _ in pairs]
            rhs = [ref[reference_prefix+key] for _, ref in pairs]
            if key == "density_gradient":
                lhs = [x for vector in lhs for x in vector]
                rhs = [x for vector in rhs for x in vector]
            scale = math.hypot(*rhs)
            if scale:
                result[f"{region}_{key}_relative_l2"] = math.hypot(*(a-b for a,b in zip(lhs,rhs)))/scale
    return result


def compare(run, literature, psi, radial):
    point, smooth, p4, helfem = references(run, literature, psi, radial)
    energy = run.get("E_total")
    row = {key: run.get(key) for key in ("id", "system_id", "family", "status", "requested_parameter",
                                         "unique_dof", "numeric_type", "mass_metric", "strategy",
                                         "E_el", "E_nn", "E_total", "block_residual_hartree",
                                         "solve_seconds", "iterations", "boundary_fraction")}
    row["Z_max"] = max(run["atomic_numbers"])
    resolved = run.get("resolved_nuclei", [])
    row["smoothing_length_min_bohr"] = min((n["length_bohr"] for n in resolved), default=None)
    row["converged"] = run["converged"]
    for field, ref in (("point", point), ("smooth", smooth)):
        if energy is not None and ref:
            row.update({field+"_ref_energy": ref[0], field+"_uncertainty": ref[1],
                        field+"_ref_id": ref[2], field+"_delta": energy-ref[0]})
    if smooth and point:
        row["regularization_delta"] = smooth[0]-point[0]
    if p4 and energy is not None:
        row["psi4_V5Z_delta"] = energy-p4["E_total"]
        row["psi4_VQZ_to_V5Z"] = p4["successive_delta"]
        row["psi4_V5Z_HOMO_delta"] = max(run["occupied_energies"])-max(p4["occupied_energies"])
        row.update({"psi4_"+k: v for k,v in spatial_error(run,p4["density_probes"]).items()})
    if "overlap_analytic_smooth" in run:
        for target in ("smooth", "point"):
            row[f"{target}_overlap_deficit"] = abs(1-run[f"overlap_analytic_{target}"])
            row.update({target+"_"+k: v for k,v in
                        spatial_error(run,run.get("density_probes", ()),f"analytic_{target}_").items()})
    if helfem and energy is not None:
        deg = helfem.get("degeneracies", [1]*len(helfem["point_orbitals"]))
        target = [a+b for a,b,n in zip(helfem["point_orbitals"], helfem["delta_orbitals"], deg)
                  for _ in range(n)]
        row["helfem_smooth_orbital_max_abs_delta"] = max(abs(a-b) for a,b in zip(run["occupied_energies"],target))
        if "orbital_radial_maxima_bohr" in run:
            target = [a+b for a,b in zip(helfem["point_radial_maxima"],helfem["delta_radial_maxima"])]
            row["helfem_smooth_radial_maximum_max_abs_delta_bohr"] = max(
                abs(a-b) for a,b in zip(run["orbital_radial_maxima_bohr"],target))
    return row


def add_self_convergence(runs, comparisons):
    # Compare identical geometry/model/placement/box with the most resolved
    # converged configuration in each mass metric. These are internal checks.
    groups = {}
    for run, row in zip(runs, comparisons):
        if row["converged"]:
            radii = [p["length_bohr"] for p in run["resolved_nuclei"]]
            key = (row["system_id"],row["family"],row["requested_parameter"],tuple(radii),
                   tuple(map(tuple,run["coordinates_bohr"])),tuple(map(tuple,run["axis_bounds_bohr"])),
                   row["mass_metric"],row["numeric_type"])
            groups.setdefault(key,[]).append((run,row))
    for group in groups.values():
        reference, target = max(group,key=lambda pair: (pair[1]["unique_dof"],pair[0]["local_quadrature_nodes"]))
        for run, row in group:
            if row["id"] == target["id"]:
                continue
            row["internal_ref_id"] = target["id"]
            row["internal_delta"] = row["E_total"]-target["E_total"]
            row.update({"internal_"+k: v for k,v in spatial_error(run,reference.get("density_probes",())).items()})



def thresholds(rows):
    groups = sorted({(r["system_id"],r["family"]) for r in rows})
    for system, family in groups:
        group = [r for r in rows if r["system_id"] == system and r["family"] == family]
        for model in ("point", "smooth"):
            metrics = {model+"_delta": [1e-2,1e-3,1e-4,1e-5,1e-6]}
            if model == "smooth":
                metrics.update({"smooth_overlap_deficit": [1e-3,1e-4,1e-5],
                                "smooth_valence_density_relative_l2": [.05,.02,.01],
                                "smooth_valence_density_gradient_relative_l2": [.1,.05,.02]})
            for metric, targets in metrics.items():
                for target in targets:
                    present = [r for r in group if metric in r]
                    uncertainty = (lambda r: r[model+"_uncertainty"]) if metric.endswith("_delta") else (lambda r: 0.)
                    credible = [r for r in present if uncertainty(r) < target
                                and r["converged"] and r["block_residual_hartree"]**2 <= .1*target]
                    qualified = [r for r in credible if abs(r[metric])+uncertainty(r) <= target]
                    row = dict(system_id=system, family=family, Z_max=group[0]["Z_max"],
                               observable=metric, target=target,
                               result="reached" if qualified else "not reached" if credible else "unresolved")
                    if qualified:
                        best = min(qualified, key=lambda r: (r["unique_dof"], r["id"]))
                        row.update(id=best["id"], unique_dof=best["unique_dof"],
                                   solve_seconds=best["solve_seconds"], absolute_error=abs(best[metric]),
                                   smoothing_length_bohr=best["smoothing_length_min_bohr"])
                    yield row


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plots(rows, folder):
    import matplotlib.pyplot as plt

    systems = sorted({r["system_id"] for r in rows if r["converged"]})
    if not systems:
        return
    for target in ("smooth", "point"):
        columns = min(3,len(systems))
        height = math.ceil(len(systems)/columns)
        fig, axes = plt.subplots(height, columns, figsize=(3.8*columns, 3.2*height), squeeze=False)
        for ax, system in zip(axes.flat, systems):
            for family in ("gygi", "harrison", "gaussian"):
                group = [r for r in rows if r["converged"] and r["system_id"] == system
                         and r["family"] == family and target+"_delta" in r]
                if group:
                    ax.loglog([r["unique_dof"] for r in group], [abs(r[target+"_delta"]) for r in group],
                              "o", label=family, alpha=.7)
            ax.set_title(system)
            ax.set_xlabel("Unique coefficients per orbital")
            ax.set_ylabel(f"Absolute {target} error (hartree)")
            if ax.has_data():
                ax.legend()
        for ax in list(axes.flat)[len(systems):]:
            ax.set_visible(False)
        fig.tight_layout()
        fig.savefig(folder/f"{target}-reference-error.svg")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent/"milestone4-results")
    parser.add_argument("--plot-dir", type=Path)
    args = parser.parse_args()
    runs = read_toml(args.data/"runs.toml")["run"]
    refs = reference_data(args.data)
    rows = [compare(r,*refs) for r in runs]
    add_self_convergence(runs,rows)
    write_csv(args.data/"comparison.csv", rows)
    write_csv(args.data/"thresholds.csv", list(thresholds(rows)))
    if args.plot_dir:
        args.plot_dir.mkdir(parents=True, exist_ok=True)
        plots(rows, args.plot_dir)


if __name__ == "__main__":
    main()
