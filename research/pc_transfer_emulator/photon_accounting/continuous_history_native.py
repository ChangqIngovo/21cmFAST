"""Stream science-resolution native source and neutral grids, comparing coeval scalars to archived Gadi."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from research.pc_transfer_emulator.fesc_validation.protocol import SEEDS, redshifts
from research.pc_transfer_emulator.validated.run import write
from tools.validate_lagrangian_slope import (
    ROOT,
    SLOPES,
    SRC,
    TEMPLATE,
    Native,
    check,
    sha,
)

from .continuous_history_bounds import attainment, feasible_interval
from .native_control import _native_audit, audit_field

BUDGETS = (
    ROOT / "research/pc_transfer_emulator/budget_match/results_l256/budget_audit.csv"
)
CASES = (
    "original_flat",
    "original_falling",
    "original_rising",
    "matched_falling",
    "matched_rising",
)
# These scales concern cross-build scalar equivalence, separate from the native photon ledger.
ARCHIVE_TOL = 1e-5


def initial_conditions(native, seed, cache):
    ic, arrays = native.box("InitialConditions", True)
    if cache is None:
        check(native.c.ComputeInitialConditions(seed, ic), "ComputeInitialConditions")
    else:
        loc = cache / f"seed{seed}"
        info = json.loads((loc / "identity.json").read_text())
        nonzero, zero = set(info["nonzero"]), set(info["zero"])
        if (
            (info["seed"], info["grid"], info["initial_grid"]) != (seed, 128, 384)
            or nonzero & zero
            or nonzero | zero != set(arrays)
            or "hires_density" not in nonzero
        ):
            raise ValueError(f"Wrong native IC schema at {loc}")
        for key in sorted(nonzero):
            a = np.load(loc / f"{key}.npy", allow_pickle=False, mmap_mode="c")
            if a.dtype != np.float32 or a.shape != arrays[key].shape:
                raise ValueError(f"Invalid {key} at {loc}")
            arrays[key] = a
            setattr(ic, key, native.ffi.from_buffer("float[]", a))
        if hashlib.sha256(arrays["hires_density"]).hexdigest() != info["IC_sha256"]:
            raise ValueError(f"Initial density digest mismatch at {loc}")
    return ic, arrays


def measure(args):
    params = Native(args.library, 128, SRC, TEMPLATE, ROOT / "src/py21cmfast/_data")
    seed = args.seed
    ic, initial = initial_conditions(params, seed, args.initial_cache)
    identity = dict(
        seed=seed,
        grid=128,
        highres_grid=384,
        box_cMpc=256.0,
        IC_sha256=hashlib.sha256(initial["hires_density"]).hexdigest(),
        library_sha256=sha(args.library),
        template_sha256=sha(TEMPLATE),
        budgets_sha256=sha(BUDGETS),
    )
    with BUDGETS.open() as f:
        ref = {
            (r["case"], float(r["z"])): r
            for r in csv.DictReader(f)
            if int(r["seed"]) == seed
        }
    epochs = args.redshifts if args.redshifts is not None else redshifts()
    baseline_yield = json.loads(TEMPLATE.read_text())["astro_params"]["POP2_ION"]
    for z in epochs:
        if z not in redshifts():
            raise ValueError(f"Redshift {z} is outside the archived campaign")
        dest = args.work / f"seed{seed}" / f"z{z:g}.json"
        if dest.exists():
            old = json.loads(dest.read_text())
            if old["identity"] != dict(**identity, z=z) or {
                r["case"] for r in old["cases"]
            } != set(CASES):
                raise ValueError(
                    f"Different source, native library or incomplete coeval cache at {dest}"
                )
            continue
        density, da = params.box("PerturbedField", True)
        check(params.c.ComputePerturbedField(z, ic, density), "ComputePerturbedField")
        c = 1.0 + da["density"].astype(np.float64)
        atoms = np.sum(c, dtype=np.float64)
        weights = np.sort(c.ravel())
        light = np.cumsum(weights)
        dense = np.cumsum(weights[::-1])
        rows = []
        for case in CASES:
            r = ref[case, z]
            arm, slope = case.split("_")
            photon_yield = baseline_yield * (
                float(r["yield_factor"]) if arm == "matched" else 1.0
            )
            source, sa = params.source(ic, density, z, SLOPES[slope], photon_yield)
            s = sa["n_ion"]
            _, stock = params.ionize(ic, density, source, z, 0)
            candidate, x = params.ionize(ic, density, source, z, 5)
            audit = audit_field(s, c, x, _native_audit(candidate))
            emitted = audit["emitted"] / atoms
            rgadi = float(r["total_source_photons"]) / float(r["total_capacity"])
            diff_s = abs(emitted - rgadi)
            diff_c = abs(atoms / float(r["total_capacity"]) - 1)
            stock_v, stock_m = (
                float(stock.mean(dtype=np.float64)),
                float(np.average(stock, weights=c)),
            )
            diff_sv = abs(stock_v - float(r["es_xHI_volume"]))
            diff_sm = abs(stock_m - float(r["es_xHI_mass"]))
            source_hash = hashlib.sha256(s).hexdigest()
            low, high = feasible_interval(light, dense, rgadi)
            if (
                abs(audit["ionization_error_per_atom"]) > 1e-6
                or audit["relative_ledger"] > 1e-9
            ):
                raise ValueError(f"Closed accounting failed at {seed}, {z}, {case}")
            rows.append(
                dict(
                    case=case,
                    xV=float(x.mean(dtype=np.float64)),
                    xM=float(np.average(x, weights=c)),
                    stock_xV=stock_v,
                    stock_xM=stock_m,
                    finite_xV=float(r["pc_xHI_volume"]),
                    finite_xM=float(r["pc_xHI_mass"]),
                    emitted_per_H=emitted,
                    archive_emitted_per_H=rgadi,
                    closed_mass_error=audit["ionization_error_per_atom"],
                    ledger=audit["relative_ledger"],
                    archived_source_sha256=r["source_sha256"],
                    source_sha256=source_hash,
                    source_hash_matches_archive=source_hash == r["source_sha256"],
                    relative_capacity_error=diff_c,
                    stock_xV_error=diff_sv,
                    stock_xM_error=diff_sm,
                    emitted_per_H_error=diff_s,
                    archive_control_pass=bool(
                        max(diff_c, diff_sv, diff_sm, diff_s) <= ARCHIVE_TOL
                    ),
                    archived_budget_volume_lower=low,
                    archived_budget_volume_upper=high,
                )
            )
        write(
            dest,
            dict(
                identity=dict(**identity, z=z),
                capacity_sha256=hashlib.sha256(c).hexdigest(),
                cases=rows,
            ),
        )
        print(f"seed {seed} z={z:g}: {len(rows)} measured native coevals", flush=True)


def summarize(args):
    rows, identities = [], []
    for seed in SEEDS:
        found = set()
        for z in redshifts():
            data = json.loads((args.work / f"seed{seed}" / f"z{z:g}.json").read_text())
            ident = data["identity"].copy()
            if (
                ident.pop("z") != z
                or ident["seed"] != seed
                or len(data["cases"]) != len(CASES)
                or {r["case"] for r in data["cases"]} != set(CASES)
            ):
                raise ValueError(f"Missing or mismatched case at {seed}, z={z}")
            found.add(json.dumps(ident, sort_keys=True))
            rows.extend(
                dict(seed=seed, z=z, capacity_sha256=data["capacity_sha256"], **r)
                for r in data["cases"]
            )
        if len(found) != 1:
            raise ValueError(f"Different ICs or inputs across redshifts for {seed}")
        identities.append(json.loads(found.pop()))
    if (
        len(
            {
                (p["library_sha256"], p["budgets_sha256"], p["template_sha256"])
                for p in identities
            }
        )
        != 1
    ):
        raise ValueError("Mixed verification data or native binaries")
    groups = {(r["seed"], r["z"], r["case"]): r for r in rows}
    pairs = []
    for seed in SEEDS:
        for z in redshifts():
            for arm in ("original", "matched"):
                lo, hi = [groups[seed, z, arm + "_" + s] for s in ("falling", "rising")]
                pairs.append(
                    dict(
                        seed=seed,
                        z=z,
                        arm=arm,
                        lower=hi["archived_budget_volume_lower"]
                        - lo["archived_budget_volume_upper"],
                        upper=hi["archived_budget_volume_upper"]
                        - lo["archived_budget_volume_lower"],
                        relative_emitted_difference=(
                            hi["emitted_per_H"] - lo["emitted_per_H"]
                        )
                        / lo["emitted_per_H"]
                        if lo["emitted_per_H"] > 0
                        else None,
                        both_saturated=min(
                            lo["archive_emitted_per_H"], hi["archive_emitted_per_H"]
                        )
                        >= 1.0,
                        verified=lo["archive_control_pass"]
                        and hi["archive_control_pass"],
                        **{
                            key: hi[key] - lo[key]
                            for key in (
                                "xV",
                                "xM",
                                "finite_xV",
                                "finite_xM",
                                "stock_xV",
                                "stock_xM",
                            )
                        },
                    )
                )
    resolved = [p for p in pairs if p["verified"] and abs(p["finite_xV"]) >= 0.01]
    controls = [p for p in pairs if p["verified"]]
    out = dict(
        coevals=len(rows),
        pairs=len(pairs),
        provenance=identities,
        native_forward_mode="Continuous-budget ES and stock ES evaluated on the same independently regenerated native grid; finite transport scalar columns are from the Gadi archive.",
        archive_control_tolerance=ARCHIVE_TOL,
        archive_control_pass=sum(r["archive_control_pass"] for r in rows),
        archive_control_pairs_pass=len(controls),
        source_hashes_exact=sum(r["source_hash_matches_archive"] for r in rows),
        max_matched_relative_emission_difference=max(
            abs(p["relative_emitted_difference"])
            for p in pairs
            if p["arm"] == "matched" and p["relative_emitted_difference"] is not None
        ),
        max_closed_mass_error=max(abs(r["closed_mass_error"]) for r in rows),
        max_ledger=max(r["ledger"] for r in rows),
        max_relative_capacity_error=max(r["relative_capacity_error"] for r in rows),
        max_stock_volume_error=max(r["stock_xV_error"] for r in rows),
        max_stock_mass_error=max(r["stock_xM_error"] for r in rows),
        max_source_per_H_error=max(r["emitted_per_H_error"] for r in rows),
        resolved_finite_contrasts=len(resolved),
        same_sign_and_resolved=sum(
            p["xV"] * p["finite_xV"] > 0 and abs(p["xV"]) >= 0.01 for p in resolved
        ),
        opposite_and_resolved=sum(
            p["xV"] * p["finite_xV"] < 0 and abs(p["xV"]) >= 0.01 for p in resolved
        ),
        below_resolution=sum(abs(p["xV"]) < 0.01 for p in resolved),
        opposite_resolved_cases=[
            {key: p[key] for key in ("seed", "z", "arm", "stock_xV", "xV", "finite_xV")}
            for p in resolved
            if abs(p["xV"]) >= 0.01 and p["xV"] * p["finite_xV"] < 0
        ],
        max_contrast_error_among_verified=max(
            (abs(p["xV"] - p["finite_xV"]) for p in controls), default=None
        ),
        selected_epochs=[],
    )
    out["by_arm"] = {}
    for arm in ("original", "matched"):
        pairs_arm = [p for p in controls if p["arm"] == arm]
        ref = [p for p in resolved if p["arm"] == arm]
        out["by_arm"][arm] = dict(
            comparable_pairs=len(pairs_arm),
            finite_resolved=len(ref),
            stock_same_sign_and_resolved=sum(
                p["stock_xV"] * p["finite_xV"] > 0 and abs(p["stock_xV"]) >= 0.01
                for p in ref
            ),
            continuous_same_sign_and_resolved=sum(
                p["xV"] * p["finite_xV"] > 0 and abs(p["xV"]) >= 0.01 for p in ref
            ),
            continuous_opposite_and_resolved=sum(
                p["xV"] * p["finite_xV"] < 0 and abs(p["xV"]) >= 0.01 for p in ref
            ),
            continuous_below_resolution=sum(abs(p["xV"]) < 0.01 for p in ref),
            mean_abs_stock_contrast_error=fmean(
                abs(p["stock_xV"] - p["finite_xV"]) for p in pairs_arm
            )
            if pairs_arm
            else None,
            mean_abs_continuous_contrast_error=fmean(
                abs(p["xV"] - p["finite_xV"]) for p in pairs_arm
            )
            if pairs_arm
            else None,
        )
    out["feasible_volume_bounds"] = attainment(rows, pairs)
    for z in (8.5, 7.5, 6.4):
        for arm in ("original", "matched"):
            sample = [p for p in controls if (p["z"], p["arm"]) == (z, arm)]
            if sample:
                out["selected_epochs"].append(
                    dict(
                        z=z,
                        arm=arm,
                        seeds=len(sample),
                        **{
                            key: fmean(p[key] for p in sample)
                            for key in (
                                "xV",
                                "xM",
                                "finite_xV",
                                "finite_xM",
                                "stock_xV",
                                "stock_xM",
                            )
                        },
                    )
                )
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    by_redshift = []
    for z in redshifts():
        for arm in ("original", "matched"):
            group = [p for p in controls if p["z"] == z and p["arm"] == arm]
            r = dict(
                z=z,
                arm=arm,
                seeds_comparable=len(group),
                seeds_planned=len(SEEDS),
                contrast="rising (+0.5) minus falling (-0.5)",
            )
            for method, vol, mass in (
                ("stock_ES_regenerated", "stock_xV", "stock_xM"),
                ("continuous_ES_regenerated", "xV", "xM"),
                ("finite_transport_Gadi", "finite_xV", "finite_xM"),
            ):
                for label, key, aggregate in (
                    ("mean_delta_xHI_volume", vol, fmean),
                    ("mean_delta_xHI_mass", mass, fmean),
                    ("min_delta_xHI_volume", vol, min),
                    ("max_delta_xHI_volume", vol, max),
                ):
                    r[f"{method}_{label}"] = (
                        aggregate(p[key] for p in group) if group else None
                    )
            by_redshift.append(r)
    with (dest / "continuous_history_native_by_redshift_N128.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(by_redshift[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(by_redshift)
    write(dest / "continuous_history_native_N128.json", out)
    with (
        (dest / "continuous_history_native_N128.csv.gz").open("wb") as h,
        gzip.GzipFile(filename="", fileobj=h, mode="wb", mtime=0) as stream,
    ):
        with io.TextIOWrapper(stream, encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "summarize"))
    parser.add_argument("--library", type=Path)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument(
        "--initial-cache",
        type=Path,
        help="Optional directory of verified saved InitialConditions arrays",
    )
    parser.add_argument("--redshifts", type=float, nargs="+")
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "measure" and args.seed and args.library:
        measure(args)
    elif args.action == "summarize" and args.output:
        summarize(args)
    else:
        parser.error("measure needs --seed and --library; summarize needs --output")
