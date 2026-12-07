"""Compare native continuous-budget ES with finite transport on paired L256 coevals."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from research.pc_analytic import packed_reference
from research.pc_transfer_emulator.budget_match import spectra as power
from research.pc_transfer_emulator.fesc_validation.protocol import SEEDS, redshifts
from research.pc_transfer_emulator.validated.run import write
from tools.validate_lagrangian_slope import ROOT, SLOPES, SRC, TEMPLATE, Native, sha

from . import native_control
from .campaign import MIN_SLOPE_EFFECT, TARGETS, primary_power, statistics


def reference_field(case, fields, metadata, root, threads):
    z, seed, arm, alpha = (metadata[k] for k in ("z", "seed", "arm", "alpha_esc"))
    if root is None:
        return packed_reference.solve(
            fields["s"], fields["c"], box_len=256.0, redshift=z, threads=threads
        )
    epoch = Path(f"seed{seed}") / f"z{z:g}"
    receipt = json.loads(
        (root / "teacher_export_metrics" / epoch / f"{arm}-{alpha:g}.json").read_text()
    )
    t = np.load(
        root / "teacher" / epoch / case.parent.name / "finite_xHI.npy",
        allow_pickle=False,
    )
    with case.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    audit = receipt["finite_audit"]
    if (
        receipt["npz_sha256"] != digest
        or receipt["finite_xHI_raw_sha256"] != hashlib.sha256(t).hexdigest()
        or t.shape != fields["c"].shape
        or (audit["redshift"], audit["box_len_cMpc"]) != (z, 256.0)
    ):
        raise ValueError(f"Finite field does not match native archive at {case}")
    return t, audit


def configured_epochs(grid, requested):
    epochs = tuple(
        requested if requested is not None else (redshifts() if grid == 32 else (7.5,))
    )
    if (
        not epochs
        or len(set(epochs)) != len(epochs)
        or any(z not in redshifts() for z in epochs)
    ):
        raise ValueError("Select unique coevals from the original 48-redshift schedule")
    return epochs


def measure(args, seed, epochs):
    config = Native(
        args.library, args.grid, SRC, TEMPLATE, ROOT / "src/py21cmfast/_data"
    )
    rows, spectral_rows, ic_hashes, capacity_hashes = [], [], set(), {}
    for z in epochs:
        for arm in ("original", "matched"):
            for slope in ("falling", "rising"):
                group = (
                    args.native
                    / f"N{args.grid}"
                    / f"seed{seed}"
                    / f"z{z:g}"
                    / f"{arm}_{slope}"
                )
                case = group / "fields.npz"
                meta = json.loads((group / "identity.json").read_text())
                if (
                    meta["seed"],
                    meta["z"],
                    meta["arm"],
                    meta["alpha_esc"],
                    meta["N"],
                    meta["DIM"],
                    meta["L"],
                    meta["log10_fesc10"],
                ) != (
                    seed,
                    z,
                    arm,
                    SLOPES[slope],
                    args.grid,
                    3 * args.grid,
                    256.0,
                    -1.22,
                ):
                    raise ValueError(f"Native provenance mismatch at {group}")
                ic_hashes.add(meta["hires_density_sha256"])
                with np.load(case, allow_pickle=False) as fields:
                    s, c = fields["s"], fields["c"]
                    if c.shape != (args.grid,) * 3 or s.shape != c.shape:
                        raise ValueError(f"Invalid geometry in {case}")
                    cap_digest = hashlib.sha256(c).hexdigest()
                    if capacity_hashes.setdefault(z, cap_digest) != cap_digest:
                        raise ValueError(
                            f"Density changed across an escape-fraction pair at {group}"
                        )
                    t, ref = reference_field(
                        case, {"s": s, "c": c}, meta, args.reference_cache, args.threads
                    )
                    config.astro.ALPHA_ESC = SLOPES[slope]
                    config.astro.POP2_ION = meta["native_audit"]["effective_pop2_ion"]
                    with native_control.archived_state(config, s, c, z) as (
                        ic,
                        density,
                        source,
                    ):
                        box, x = config.ionize(ic, density, source, z, 5)
                    audit = native_control.audit_field(
                        s, c, x, native_control._native_audit(box)
                    )
                    m = statistics(x, c, s, t)
                    reference, candidate = (
                        power.spectra(field, c, 256.0) for field in (t, x)
                    )
                    mask = np.asarray(reference["primary_shell"], dtype=bool)
                    mean_finite = float(np.mean(c * t))
                    m.update(
                        primary_power(
                            candidate["delta2_B"],
                            reference["delta2_B"],
                            mask,
                            m["mean_B"],
                            mean_finite,
                        )
                    )
                    if tuple(epochs) == tuple(redshifts()):
                        spectral_rows.append(
                            dict(
                                seed=seed,
                                z=z,
                                arm=arm,
                                slope=slope,
                                finite=dict(**reference, mean_B=mean_finite),
                                continuous=dict(**candidate, mean_B=m["mean_B"]),
                            )
                        )
                    if abs(ref["emitted"] - audit["emitted"]) > 1e-11 * max(
                        1.0, audit["emitted"]
                    ):
                        raise ValueError(f"Reference photon budget mismatch at {group}")
                    row = dict(
                        seed=seed,
                        z=z,
                        arm=arm,
                        slope=slope,
                        emitted_per_H=audit["emitted"] / audit["total_capacity"],
                        xV=m["xHI_volume"],
                        xM=m["xHI_mass"],
                        finite_xV=float(t.mean()),
                        finite_xM=float(np.average(t, weights=c)),
                        closed_mass_error=audit["ionization_error_per_atom"],
                        relative_ledger=audit["relative_ledger"],
                        MAE=m["MAE_vs_finite"],
                        core_tp=m["core_tp"],
                        core_fp=m["core_fp"],
                        core_fn=m["core_fn"],
                        core_pass=m["core_precision_recall_pass"],
                        false_saturation=m["false_saturation"],
                        missed_saturation=m["missed_saturation"],
                        finite_signal=not m["zero_reference_mean_B"],
                        raw_power_error=m["max_primary_fractional_power_error"],
                        normalized_power_error=m[
                            "max_primary_normalized_fractional_power_error"
                        ],
                        both_power_5pct=m["both_primary_power_pass_5pct"],
                        primary_all_defined=m["primary_all_defined"],
                        source_sha256=hashlib.sha256(s).hexdigest(),
                    )
                    rows.append(row)
        print(f"N{args.grid} seed {seed} z={z:g} scored", flush=True)
    if len(ic_hashes) != 1:
        raise ValueError(f"Initial phases changed for seed {seed}")
    write(
        args.work / f"seed{seed}.json",
        dict(
            grid=args.grid,
            seed=seed,
            redshifts=epochs,
            IC_sha256=ic_hashes.pop(),
            library_sha256=sha(args.library),
            template_sha256=sha(TEMPLATE),
            rows=rows,
            spectra=spectral_rows,
        ),
    )


def summary(args, epochs):
    rows, spectral_rows, provenance = [], [], []
    for seed in SEEDS:
        run = json.loads((args.work / f"seed{seed}.json").read_text())
        cases = run.pop("rows")
        spectral_rows.extend(run.pop("spectra", []))
        expected = {
            (seed, z, arm, slope)
            for z in epochs
            for arm in ("original", "matched")
            for slope in ("falling", "rising")
        }
        if (
            seed != run["seed"]
            or args.grid != run["grid"]
            or tuple(run["redshifts"]) != epochs
            or len(cases) != len(expected)
            or {(r["seed"], r["z"], r["arm"], r["slope"]) for r in cases} != expected
        ):
            raise ValueError(f"Incomplete coeval matrix for seed {seed}")
        provenance.append(run)
        rows.extend(cases)
    if len({(r["library_sha256"], r["template_sha256"]) for r in provenance}) != 1:
        raise ValueError("Mixed native libraries or templates")

    pairs = []
    groups = {(r["seed"], r["z"], r["arm"], r["slope"]): r for r in rows}
    for seed in SEEDS:
        for z in epochs:
            for arm in ("original", "matched"):
                lo, hi = [
                    groups[seed, z, arm, slope] for slope in ("falling", "rising")
                ]
                if arm == "matched" and not np.isclose(
                    lo["emitted_per_H"], hi["emitted_per_H"], rtol=2e-6, atol=0.0
                ):
                    raise ValueError(
                        f"Matched source budgets differ for seed {seed}, z={z:g}"
                    )
                pairs.append(
                    {
                        "seed": seed,
                        "z": z,
                        "arm": arm,
                        **{
                            key: hi[key] - lo[key]
                            for key in ("xV", "xM", "finite_xV", "finite_xM")
                        },
                    }
                )
    signal = [r for r in rows if r["finite_signal"]]
    resolved = [p for p in pairs if abs(p["finite_xV"]) >= MIN_SLOPE_EFFECT]

    def one_percent(r):
        return (
            r["primary_all_defined"]
            and r["normalized_power_error"] is not None
            and max(r["normalized_power_error"], r["raw_power_error"]) <= 0.01
        )

    out = dict(
        provenance=provenance,
        box_cMpc=256.0,
        grid=args.grid,
        coevals=len(rows),
        pairs=len(pairs),
        max_abs_closed_mass_error=max(abs(r["closed_mass_error"]) for r in rows),
        max_ledger=max(r["relative_ledger"] for r in rows),
        mean_field_MAE=fmean(r["MAE"] for r in rows),
        max_field_MAE=max(r["MAE"] for r in rows),
        signal_coevals=len(signal),
        false_saturations=sum(r["false_saturation"] for r in rows),
        missed_saturations=sum(r["missed_saturation"] for r in rows),
        core_pass_coevals=sum(r["core_pass"] for r in rows),
        both_power_pass_1pct=sum(one_percent(r) for r in signal),
        both_power_pass_5pct=sum(bool(r["both_power_5pct"]) for r in signal),
        joint_1pct_pass_coevals=sum(
            r["core_pass"]
            and not (r["false_saturation"] or r["missed_saturation"])
            and (not r["finite_signal"] or one_percent(r))
            for r in rows
        ),
        resolved_volume_contrasts=len(resolved),
        effect_floor=MIN_SLOPE_EFFECT,
        same_sign_and_resolved=sum(
            p["xV"] * p["finite_xV"] > 0.0 and abs(p["xV"]) >= MIN_SLOPE_EFFECT
            for p in resolved
        ),
        opposite_sign_resolved_in_both=sum(
            p["xV"] * p["finite_xV"] < 0.0 and abs(p["xV"]) >= MIN_SLOPE_EFFECT
            for p in resolved
        ),
        opposite_sign_at_any_candidate_amplitude=sum(
            p["xV"] * p["finite_xV"] < 0.0 for p in resolved
        ),
        below_resolution=sum(abs(p["xV"]) < MIN_SLOPE_EFFECT for p in resolved),
        max_volume_contrast_error=max(abs(p["xV"] - p["finite_xV"]) for p in pairs),
        selected_epochs=[],
    )
    for z in (8.5, 7.5, 6.4):
        if z not in epochs:
            continue
        for arm in ("original", "matched"):
            sample = [p for p in pairs if (p["z"], p["arm"]) == (z, arm)]
            out["selected_epochs"].append(
                dict(
                    z=z,
                    arm=arm,
                    **{
                        k: fmean(p[k] for p in sample)
                        for k in ("xV", "xM", "finite_xV", "finite_xM")
                    },
                )
            )
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / f"continuous_history_N{args.grid}"
    if epochs == tuple(redshifts()):
        if len(spectral_rows) != len(rows):
            raise ValueError(
                "Incomplete spectra in full-redshift history; rerun measure"
            )
        fixed_xhi = equal_fraction_power(spectral_rows)
        primary = [r for r in fixed_xhi if r["primary"]]
        out["matched_xHI_power"] = dict(
            expected_crossings=len(SEEDS) * 4 * len(TARGETS),
            all_targets=summarize_shell_ratios(primary),
            per_target=[
                dict(
                    target=target,
                    **summarize_shell_ratios(
                        [r for r in primary if r["target"] == target]
                    ),
                )
                for target in TARGETS
            ],
            observable="Real-space B=xHI*(1+delta). Power ratio = continuous closed ES / finite transport.",
            interpolation="Linear in volume-mean xHI at the unique crossing of each separate coeval history.",
            normalized_ratio="Raw shell power divided by its own endpoint volume-mean B squared before interpolation. Zero-mean endpoints have undefined normalized power.",
            target_normalized_ratio="Interpolated raw shell power divided by the square of the separately interpolated volume-mean B at the target.",
        )
        save_csv(
            args.output / f"continuous_history_matched_power_N{args.grid}.csv.gz",
            fixed_xhi,
        )
    write(stem.with_suffix(".json"), out)
    # The case matrix lets readers apply independent accuracy and sign thresholds.
    save_csv(stem.with_suffix(".csv.gz"), rows)


def summarize_shell_ratios(primary):
    groups = {(r["seed"], r["arm"], r["slope"], r["target"]) for r in primary}
    bracketed = {
        (r["seed"], r["arm"], r["slope"], r["target"])
        for r in primary
        if r["continuous_status"] in ("interpolated", "exact")
        and r["finite_status"] in ("interpolated", "exact")
    }
    result = dict(
        histories_at_targets=len(groups),
        both_models_bracketed=len(bracketed),
        primary_shell_targets=len(primary),
        raw_defined=sum(r["raw_ratio"] is not None for r in primary),
    )
    for name in ("normalized", "target_normalized"):
        key = name + "_ratio"
        defined = [
            r for r in primary if r["raw_ratio"] is not None and r[key] is not None
        ]
        errors = [max(abs(r["raw_ratio"] - 1), abs(r[key] - 1)) for r in defined]
        result[name] = dict(
            all_shells_defined_histories=sum(
                all(
                    r["raw_ratio"] is not None and r[key] is not None
                    for r in primary
                    if (r["seed"], r["arm"], r["slope"], r["target"]) == group
                )
                for group in groups
            ),
            joint_defined=len(errors),
            joint_within_1pct=sum(e <= 0.01 for e in errors),
            joint_within_5pct=sum(e <= 0.05 for e in errors),
        )
    return result


def interpolate_power(first, last, weight, mean_first, mean_last):
    """Interpolate mean B and shell powers in volume-averaged xHI."""
    first, last = (np.asarray(v, dtype=float) for v in (first, last))
    w = weight
    mean = (1 - w) * mean_first + w * mean_last
    raw = (1 - w) * first + w * last
    return dict(
        mean_B_at_target=mean,
        raw=raw,
        normalized=((1 - w) * first / mean_first**2 + w * last / mean_last**2)
        if min(mean_first, mean_last) > 0
        else None,
        target_normalized=raw / mean**2 if mean > 0 else None,
    )


def equal_fraction_power(rows):
    results = []
    for seed in SEEDS:
        for arm in ("original", "matched"):
            for slope in ("falling", "rising"):
                curves = [
                    r
                    for r in rows
                    if (r["seed"], r["arm"], r["slope"]) == (seed, arm, slope)
                ]
                if {r["z"] for r in curves} != set(redshifts()) or len(curves) != len(
                    redshifts()
                ):
                    raise ValueError("Missing or repeated spectral epoch")
                spectra = curves[0]["finite"]
                for target in TARGETS:
                    measurements = {}
                    for method in ("continuous", "finite"):
                        by_z = {r["z"]: r[method] for r in curves}
                        matched = power.match_history(list(by_z.items()), target)
                        values = None
                        if matched["delta2_B"] is not None:
                            earlier, later = (
                                by_z[matched[k]] for k in ("z_earlier", "z_later")
                            )
                            values = interpolate_power(
                                earlier["delta2_B"],
                                later["delta2_B"],
                                matched["weight_later"],
                                earlier["mean_B"],
                                later["mean_B"],
                            )
                        measurements[method] = matched, values
                    for i, k in enumerate(spectra["k_cMpc_inv"]):
                        r = dict(
                            seed=seed,
                            arm=arm,
                            slope=slope,
                            target=target,
                            k_cMpc_inv=k,
                            modes=spectra["modes"][i],
                            primary=spectra["primary_shell"][i],
                        )
                        for method, (m, values) in measurements.items():
                            for key in (
                                "status",
                                "z_earlier",
                                "z_later",
                                "weight_later",
                            ):
                                r[f"{method}_{key}"] = m[key]
                            r[f"{method}_mean_B_at_target"] = (
                                None if values is None else values["mean_B_at_target"]
                            )
                            for key in ("raw", "normalized", "target_normalized"):
                                v = None if values is None else values[key]
                                r[f"{method}_{key}"] = (
                                    None if v is None else float(v[i])
                                )
                        for key in ("raw", "normalized", "target_normalized"):
                            ratio = power._ratio(
                                r[f"continuous_{key}"], r[f"finite_{key}"]
                            )
                            r[f"{key}_ratio"] = None if ratio is None else float(ratio)
                        results.append(r)
    return results


def save_csv(destination, rows):
    with (
        destination.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as stream,
    ):
        with io.TextIOWrapper(stream, encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "summarize"))
    parser.add_argument(
        "--native",
        type=Path,
        help="Parent of N32 or N128 from tools/validate_lagrangian_slope.py --save-fields",
    )
    parser.add_argument(
        "--library",
        type=Path,
        help="Shared object compiled with continuous-budget enabled",
    )
    parser.add_argument("--grid", type=int, choices=(32, 128), required=True)
    parser.add_argument(
        "--seed", type=int, choices=SEEDS, help="Measure only this seed"
    )
    parser.add_argument(
        "--redshifts",
        type=float,
        nargs="+",
        help="Defaults to the full 48 at N32 and z=7.5 at N128",
    )
    parser.add_argument(
        "--reference-cache",
        type=Path,
        help="Optional teacher/ and teacher_export_metrics/ receipt tree",
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--work", type=Path, required=True, help="Per-seed scratch JSON"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination directory for the compressed cases and summary",
    )
    args = parser.parse_args()
    epochs = configured_epochs(args.grid, args.redshifts)
    if args.action == "measure":
        if args.library is None or args.native is None:
            parser.error("measure requires --native and --library")
        for seed in SEEDS if args.seed is None else (args.seed,):
            measure(args, seed, epochs)
    else:
        if args.output is None:
            parser.error("summarize requires --output")
        summary(args, epochs)


if __name__ == "__main__":
    main()
