"""Attribute slope differences to photon supply, escape and density weighting.

Run on the archived budget_match reports directory, or on a new report with
the same CSV schema. All mass and volume differences are rising minus falling,
in units of the total H mass and box volume respectively.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

SLOPES = ("falling", "rising")
ARMS = ("original", "matched")
CASES = {f"{a}_{s}" for a in ARMS for s in SLOPES} | {"original_flat"}


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _num(row, key):
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value in {key}")
    return value


def inventory(row):
    """Return dimensionless inventories in common units, one mean H budget."""
    c = _num(row, "total_capacity")
    if c <= 0:
        raise ValueError("Expected a positive total H capacity")
    result = {out: _num(row, col) / c for out, col in {
        "emitted": "total_source_photons", "absorbed": "pc_absorbed_photons",
        "escaped": "pc_escaped_photons", "unresolved": "pc_unresolved_photons",
        "es_ions": "es_inferred_ionized_atoms"}.items()}
    for model in ("es", "pc"):
        for weight in ("mass", "volume"):
            name = f"{model}_xHI_{weight}"
            result[name] = _num(row, name)
            if not 0 <= result[name] <= 1:
                raise ValueError(f"Neutral fraction outside unit interval in {name}")
        result[f"{model}_mass_minus_volume"] = result[f"{model}_xHI_mass"] - result[f"{model}_xHI_volume"]
    # An atom count inferred from an ES field includes all ionization represented by that field.
    result["es_ions_minus_emitted"] = result["es_ions"] - result["emitted"]
    return result


def decompose(falling, rising):
    delta = {key: rising[key] - falling[key] for key in falling}
    from_pc_inventory = -delta["emitted"] + delta["escaped"] + delta["unresolved"]
    from_es_inventory = -delta["emitted"] - delta["es_ions_minus_emitted"]
    delta.update(pc_mass_from_ledger=from_pc_inventory,
                 pc_volume_from_ledger=from_pc_inventory - delta["pc_mass_minus_volume"],
                 es_mass_from_counts=from_es_inventory,
                 es_volume_from_counts=from_es_inventory - delta["es_mass_minus_volume"])
    return delta


def _verify_inventory(row, measures):
    """Audit against independently rounded CSV values, including both field masses."""
    source = measures["emitted"]
    if source < 0:
        raise ValueError("Negative source inventory")
    measured = measures["absorbed"] + measures["escaped"] + measures["unresolved"]
    if (not math.isclose(source, measured, rel_tol=1e-10, abs_tol=1e-14)
            or abs(1. - measures["pc_xHI_mass"] - measures["absorbed"]) > 1e-10
            or abs(1. - measures["es_xHI_mass"] - measures["es_ions"]) > 1e-10):
        raise ValueError(f"Photon or field inventory failed for {row['case']} {row['seed']} z={row['z']}")
    # The finite PC ledger uses high-precision accumulator totals before they are stored in CSV.
    ledger = _num(row, "pc_relative_ledger")
    if abs(ledger) > 1e-10:
        raise ValueError("Reported PC ledger failed")
    return abs(ledger)


def _epochs(audit):
    groups = defaultdict(dict)
    ledger_max = 0.
    for row in audit:
        key = (int(row["seed"]), _num(row, "z"))
        case = row["case"]
        if case not in CASES or case in groups[key]:
            raise ValueError(f"Unknown or duplicate coeval {key} {case}")
        measures = inventory(row)
        ledger_max = max(ledger_max, _verify_inventory(row, measures))
        groups[key][case] = measures
    seeds, epochs = sorted({s for s, _ in groups}), sorted({z for _, z in groups}, reverse=True)
    if (not seeds or len(groups) != len(seeds) * len(epochs)
            or any(set(g) != CASES for g in groups.values())):
        raise ValueError("Expected a complete seed × redshift × case matrix")
    return groups, seeds, epochs, ledger_max


def _pair_index(pairs):
    index = {}
    for row in pairs:
        key = int(row["seed"]), _num(row, "z"), row["arm"]
        if key in index:
            raise ValueError(f"Duplicate paired row {key}")
        index[key] = row
    return index


def analyze(audit_path, paired_path):
    coevals, seeds, epochs, max_ledger = _epochs(_read(audit_path))
    paired = _pair_index(_read(paired_path))
    if set(paired) != {(s, z, arm) for s, z in coevals for arm in ARMS}:
        raise ValueError("Audit and paired tables cover different epochs")
    counts = Counter()
    max_residual = 0.
    by_z = []
    for z in epochs:
        for arm in ARMS:
            rows, opposite = [], []
            for seed in seeds:
                g = coevals[seed, z]
                f, r = (g[f"{arm}_{s}"] for s in SLOPES)
                d = decompose(f, r)
                raw = paired[seed, z, arm]
                for model in ("es", "pc"):
                    for weight in ("mass", "volume"):
                        k = f"{model}_xHI_{weight}"
                        if abs(d[k] - _num(raw, "delta_" + k)) > 1e-12:
                            raise ValueError(f"Archived paired result differs from audit: {seed} {z} {arm} {k}")
                opposes = d["es_xHI_volume"] * d["pc_xHI_volume"] < 0.
                if str(opposes) != raw["opposite_volume_ordering"]:
                    raise ValueError("Inconsistent volume ordering in archived reports")
                if opposes:
                    opposite.append(seed)
                for model, source in (("es", "counts"), ("pc", "ledger")):
                    for w in ("mass", "volume"):
                        max_residual = max(max_residual, abs(d[f"{model}_xHI_{w}"] - d[f"{model}_{w}_from_{source}"]))
                rows.append(d)
            counts[arm] += len(opposite)
            by_z.append(dict(arm=arm, z=z, opposite_volume_ordering_seeds=opposite,
                             mean_rising_minus_falling={k: fmean(d[k] for d in rows) for k in rows[0]}))
    obs = {}
    for z in (7.5, 6.4):
        if z not in epochs:
            continue
        detail = {}
        for slope in SLOPES:
            group = [coevals[s, z]["matched_" + slope] for s in seeds]
            def ratio(k):
                vals = [row[k]/row["emitted"] for row in group if row["emitted"] > 0]
                return {"mean": fmean(vals), "min": min(vals), "max": max(vals)} if vals else None
            detail[slope] = dict(es_atoms_per_emitted=ratio("es_ions"), pc_escaped_per_emitted=ratio("escaped"),
                                 pc_absorbed_per_emitted=ratio("absorbed"), pc_unresolved_per_emitted=ratio("unresolved"),
                                 mean_source_per_H=fmean(row["emitted"] for row in group),
                                 mean_pc_xHI_mass=fmean(row["pc_xHI_mass"] for row in group))
        obs[str(z)] = detail
    return dict(source_sha256={k: hashlib.sha256(p.read_bytes()).hexdigest()
                              for k, p in (("budget_audit.csv", audit_path), ("per_epoch.csv", paired_path))},
                seeds=seeds, redshifts=epochs, coevals=len(CASES)*len(coevals),
                max_reported_pc_relative_ledger=max_ledger, max_abs_decomposition_error=max_residual,
                opposite_volume_ordering_seed_epochs={arm: counts[arm] for arm in ARMS},
                matched_budget_detail=obs, by_redshift=by_z)


def brief(results):
    """Keep the two diagnostic redshifts and the full list of reversal redshifts."""
    compact = {k: value for k, value in results.items() if k != "by_redshift"}
    compact["reversal_redshifts"] = {
        arm: {str(r["z"]): r["opposite_volume_ordering_seeds"] for r in results["by_redshift"]
              if r["arm"] == arm and r["opposite_volume_ordering_seeds"]} for arm in ARMS
    }
    compact["selected_redshifts"] = [r for r in results["by_redshift"] if r["z"] in (7.5, 6.4)]
    return compact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--brief", action="store_true", help="Summarize reversals and the z=7.5 and 6.4 examples")
    args = parser.parse_args()
    results = analyze(args.reports / "budget_audit.csv", args.reports / "per_epoch.csv")
    print(json.dumps(brief(results) if args.brief else results, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
