"""Paired yield intervention and sign diagnostics on archived coeval photon inventories.

Run from the repository root:
python -m research.pc_transfer_emulator.photon_accounting.slope_attribution
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from .diagnose import ARMS, SLOPES, _epochs, _read, decompose

ARCHIVE = Path(__file__).resolve().parents[1] / "budget_match" / "results_l256"
FLOOR = .01
TOL = 1.e-10


def terms(falling, rising):
    """Return rising-minus-falling terms per H atom, using counts and both field weightings."""
    d = decompose(falling, rising)
    # Subtract obligatory super-saturation surplus before attributing the deficit
    # to the transport prescription. These coevals have no recombinations or X-rays.
    surplus = max(rising["emitted"] - 1., 0.) - max(falling["emitted"] - 1., 0.)
    closed_mass = -d["emitted"] + surplus
    retention = d["escaped"] + d["unresolved"] - surplus
    # A_stock - min(E, C), expressed in units of C, can be positive or negative.
    stock_excess = d["es_ions_minus_emitted"] + surplus
    by_term = dict(source=d["emitted"], escaped=d["escaped"], pending=d["unresolved"],
                   surplus=surplus, closed_mass=closed_mass, unused_capacity_budget=retention,
                   stock_ion_excess=stock_excess, stock_cov=d["es_mass_minus_volume"],
                   finite_cov=d["pc_mass_minus_volume"], stock_volume=d["es_xHI_volume"],
                   finite_volume=d["pc_xHI_volume"])
    residuals = (
        d["pc_xHI_mass"] - (closed_mass + retention),
        d["es_xHI_mass"] - (closed_mass - stock_excess),
        d["pc_xHI_volume"] - (closed_mass + retention - by_term["finite_cov"]),
        d["es_xHI_volume"] - (closed_mass - stock_excess - by_term["stock_cov"]),
    )
    return by_term, max(map(abs, residuals))


def predictions(row):
    """Volume-contrast estimates without using the finite neutral-field covariance."""
    closed = row["closed_mass"]
    retained = row["unused_capacity_budget"]
    return {
        "stock": row["stock_volume"],
        "closed_mass_only": closed,
        "finite_inventory_only": closed + retained,
        "closed_mass_plus_stock_density_weighting": closed - row["stock_cov"],
        "finite_inventory_plus_stock_density_weighting": closed + retained - row["stock_cov"],
    }


def sign_score(candidate, reference, floor):
    """Keep the same finite-reference cohort for every predictor, including abstentions."""
    pairs = list(zip(candidate, reference, strict=True))
    resolved = [(p, r) for p, r in pairs if abs(r) > floor]
    both = [(p, r) for p, r in resolved if abs(p) > floor]
    return dict(finite_resolved=len(resolved), both_resolved=len(both),
                same=sum(p*r > 0 for p, r in both), reversed=sum(p*r < 0 for p, r in both),
                unresolved_prediction=len(resolved)-len(both),
                all_contrasts_mean_abs_error=fmean(abs(p-r) for p, r in pairs))


def summarize_signs(rows, floor):
    reference = [r["finite_volume"] for r in rows]
    estimates = [predictions(r) for r in rows]
    return {k: sign_score([e[k] for e in estimates], reference, floor) for k in estimates[0]}


def mean_terms(rows, columns):
    return [fmean(r[c] for r in rows) for c in columns]


def saturation_bounds(groups, floor):
    """At E >= C every positive-capacity cell of a closed box must be fully ionized."""
    volumes = [r["pc_xHI_volume"] for cases in groups.values() for r in cases.values() if r["emitted"] >= 1.]
    pairs = {}
    for arm in ARMS:
        contrasts = []
        for cases in groups.values():
            lo, hi = cases[f"{arm}_falling"], cases[f"{arm}_rising"]
            if min(lo["emitted"], hi["emitted"]) >= 1.:
                contrasts.append(hi["pc_xHI_volume"]-lo["pc_xHI_volume"])
        pairs[arm] = dict(both_saturated=len(contrasts),
                          finite_contrast_at_least_floor=sum(abs(x) >= floor for x in contrasts))
    return dict(closed_saturated=len(volumes), finite_volume_positive=sum(v > 0. for v in volumes),
                finite_volume_at_least_floor=sum(v >= floor for v in volumes),
                maximum_finite_volume=max(volumes, default=0.), by_arm=pairs)


def analyze(path, floor=FLOOR):
    if not math.isfinite(floor) or floor <= 0:
        raise ValueError("The resolved-contrast floor must be positive")
    audit = _read(path)
    groups, seeds, redshifts, ledger_max = _epochs(audit)
    # Capacity must be the same on both sides of each controlled contrast.
    capacities = {}
    for r in audit:
        key = int(r["seed"]), float(r["z"])
        capacity = float(r["total_capacity"])
        if not math.isclose(capacity, capacities.setdefault(key, capacity), rel_tol=1e-12):
            raise ValueError(f"Density normalization varies between cases at {key}")
    samples = {a: {} for a in ARMS}
    residual = 0.
    for key, cases in groups.items():
        for arm in ARMS:
            row, error = terms(*(cases[f"{arm}_{s}"] for s in SLOPES))
            samples[arm][key] = row
            residual = max(residual, error)
    if residual > TOL:
        raise ValueError(f"Reconstructed neutral fractions disagree by {residual}")
    columns = list(next(iter(samples["original"].values())))
    by_z = []
    for z in redshifts:
        orig, matched = (mean_terms([samples[a][s, z] for s in seeds], columns) for a in ARMS)
        by_z.append(dict(z=z, original=orig, matched=matched,
                         original_minus_matched=[o-m for o, m in zip(orig, matched, strict=True)]))
    scores = {}
    for arm, records in samples.items():
        rows = list(records.values())
        scores[arm] = dict(
            sign_at_zero=summarize_signs(rows, 0.)["stock"],
            sign_at_science_floor=summarize_signs(rows, floor),
            resolved_stock_reversals_by_z={
                z: [s for s in seeds if min(abs(records[s, z][m]) for m in ("stock_volume", "finite_volume")) > floor
                    and records[s, z]["stock_volume"]*records[s, z]["finite_volume"] < 0]
                for z in redshifts},
        )
        scores[arm]["resolved_stock_reversals_by_z"] = {
            z: hit for z, hit in scores[arm]["resolved_stock_reversals_by_z"].items() if hit}
    definitions = dict(
        contrast="rising minus falling; inventories per H atom; positive volume means rising leaves more HI",
        source="E/C", escaped="finite-ray escape/C", pending="unresolved packet photons/C",
        surplus="max(E/C-1,0)", closed_mass="1-min(E/C,1)",
        unused_capacity_budget="(min(E,C)-A_finite)/C = escaped + pending - surplus",
        stock_ion_excess="(A_stock-min(E,C))/C",
        stock_cov="stock xHI_mass-xHI_volume = cov(C_cell/mean(C_cell),xHI_stock)",
        finite_cov="finite xHI_mass-xHI_volume = cov(C_cell/mean(C_cell),xHI_finite)",
        arm_difference="Original minus matched removes the imposed yield normalization; its response includes changes in absorption and placement. Matched retains spatial source differences and the measured small emission mismatch.",
        scores="finite_volume is measured independently of predictor inputs. Finite-inventory estimates use measured escaped/pending photons and are diagnostic controls, not source-only predictions. Reconstructing volume with its own covariance is an identity and is excluded from sign scoring.",
        units="Per-redshift vectors follow the columns below. Each vector averages the same paired seeds.",
    )
    return dict(source=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                seeds=seeds, coevals=len(audit), seed_epoch_count=len(groups), effect_floor=floor,
                max_reported_ledger=ledger_max, max_abs_identity_error=residual, definitions=definitions,
                columns=columns, comparisons=scores, saturation=saturation_bounds(groups, floor),
                by_redshift=by_z)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=ARCHIVE / "budget_audit.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--effect-floor", type=float, default=FLOOR)
    args = parser.parse_args()
    report = json.dumps(analyze(args.audit, args.effect_floor), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")
