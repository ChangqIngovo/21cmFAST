"""Summarize completed native controls, retaining failures and undefined PS."""

import json

import numpy as np

from research.c2ray_teacher import runner
from research.pc_transfer_emulator.native_replay import replay

from . import island_validation_data as panel
from .c2ray_es_compare import _write
from .c2ray_grid_checks import compare_fields

# (reference, other, common grid). For refinement, use finer denominators.
PAIRS = {
    "rate": ("base", "rate", 24),
    "clump2": ("base", "clump2", 24),
    "16_vs_24": ("base", "mesh16", 16),
    "24_vs_32": ("mesh32", "base", 16),
    "24_vs_32_target24": ("mesh32", "base", 24),
    "dt_vs_half": ("time2", "base", 24),
    "half_vs_quarter": ("time4", "time2", 24),
}


def _load(path):
    return json.loads(path.read_text())


def _endpoints(root, result):
    path = root / "endpoints.npz"
    if replay.digest(path) != result["endpoints_sha256"]:
        raise ValueError("Endpoint fields changed")
    with np.load(path, allow_pickle=False) as inp:
        return {k: inp[k] for k in inp.files}


def _compare(root, results, name):
    ref, other, n = PAIRS[name]
    rows = []
    for arm in panel.ARMS:
        a, b = (_endpoints(root / k / arm, results[k][arm]) for k in (ref, other))
        for i, z in enumerate(panel.EPOCHS):
            left, right = ({key: v[i] for key, v in f.items()} for f in (a, b))
            ref_rec, other_rec = (
                results[k][arm]["history"][i]["native_cumulative_totrec_per_nucleus"]
                for k in (ref, other)
            )
            rows.append(
                dict(
                    arm=arm,
                    z=z,
                    delta_native_cumulative_totrec_per_nucleus=other_rec - ref_rec,
                    **compare_fields(left, right, n),
                )
            )
    for left, right in zip(
        rows[: len(panel.EPOCHS)], rows[len(panel.EPOCHS) :], strict=True
    ):
        for metric in ("volume", "mass"):
            key = f"delta_{metric}_pp"
            left[f"delta_{metric}_response_pp"] = right[
                f"delta_{metric}_response_pp"
            ] = right[key] - left[key]
    temp = root / (name + ".csv.tmp")
    temp.unlink(missing_ok=True)
    _write(temp, rows)
    temp.replace(root / (name + ".csv"))
    return {
        "reference": ref,
        "other": other,
        "common_dimension": n,
        "fields": len(rows),
        "mean_MAE_xHI": float(np.mean([r["MAE_xHI"] for r in rows])),
        "power_5pct_passed": sum(r["both_primary_pass_5pct"] is True for r in rows),
        "power_undefined": sum(bool(r["power_undefined"]) for r in rows),
        **{
            key: max((r[key] for r in rows if r[key] is not None), default=None)
            for key in (
                "max_raw_error_pct",
                "max_normalized_error_pct",
                "max_abs_delta_xHI",
            )
        },
        **{
            "max_abs_" + key: max(abs(r[key]) for r in rows)
            for key in (
                "delta_mass_pp",
                "delta_volume_pp",
                "delta_volume_response_pp",
                "delta_mass_response_pp",
                "delta_native_cumulative_totrec_per_nucleus",
                "MAE_T_K",
            )
        },
        **{
            k: sum(r[k] for r in rows)
            for k in ("changed_neutral_grids", "missed_islands", "false_islands")
        },
    }


def _trend(pairs, coarse, fine):
    if coarse not in pairs or fine not in pairs:
        return None
    first, last = pairs[coarse], pairs[fine]
    return {
        "mean_MAE_decreased": last["mean_MAE_xHI"] < first["mean_MAE_xHI"],
        "max_volume_error_decreased": last["max_abs_delta_volume_pp"]
        < first["max_abs_delta_volume_pp"],
        "finest_all_primary_5pct": last["power_5pct_passed"] == last["fields"],
    }


def collect(root, identity):
    """Called under a process lock. No queued dependency or separate aggregator."""
    expected = ["base"]
    if not identity["audit_only"]:
        expected += list(
            dict.fromkeys(
                k for a, b, _ in PAIRS.values() for k in (a, b) if k != "base"
            )
        )
    results = {case: {} for case in expected}
    waiting = []
    for case in expected:
        for arm in panel.ARMS:
            path = root / case / arm / "summary.json"
            if path.exists():
                results[case][arm] = _load(path)
            else:
                waiting.append(f"{case}/{arm}")
    comparisons = {}
    for name, (a, b, _) in PAIRS.items():
        if all(len(results.get(k, {})) == 2 for k in (a, b)):
            cache = root / (name + ".json")
            if not cache.exists():
                runner._write_json(cache, _compare(root, results, name))
            comparisons[name] = _load(cache)
    base = results["base"]
    budgets = {
        k: {a: v["photons"]["ledger"]["passed"] for a, v in arms.items()}
        for k, arms in results.items()
    }
    passed = all(budgets["base"].values())
    report = {
        **identity,
        "requested_runs_complete": not waiting,
        "missing": waiting,
        "source_history": {a: r["source"] for a, r in base.items()},
        "photon_conservation": budgets,
        "density_update": {a: r["density"] for a, r in base.items()},
        "subgrid_sensitivity": comparisons.get("clump2"),
        "spatial_refinement": _trend(comparisons, "16_vs_24", "24_vs_32"),
        "temporal_refinement": _trend(comparisons, "dt_vs_half", "half_vs_quarter"),
        "comparisons": comparisons,
        "production_teacher": "unconfirmed"
        if passed
        else "blocked_by_reference_ledger",
    }
    lines = [
        f"Production teacher: {report['production_teacher']}",
        f"Archived source mapping verified. SFR control: {'ready' if 'rate' in comparisons else 'not measured'}",
        "arm archived/SFR_to_z6.5 archived/SFR_to_end max_cumulative_TV active/nominal max_nominal max_active abs_sum/active signed/active peak_z density_HII_peak_pp gas_drift_max_pp",
    ]
    for arm, r in base.items():
        source, p, d = r["source"], r["photons"], r["density"]
        values = [
            source["archived_over_sfr_to_z6p5"],
            source["archived_over_sfr_post_startup"],
            source["max_cumulative_coeval_tv"],
            r["timing"]["sed_transport_photons_over_nominal"],
            p["ledger"]["max_step_nominal_residual"],
            p["ledger"]["max_step_transported_residual"],
            p["absolute_imbalance_over_active"],
            p["residuals"]["transported"]["cumulative_signed_residual"],
            p["peak_active_step"]["z"],
            d["HII"]["density"]["peak_abs_pp"],
            d["gas"]["max_abs_drift_pp"],
        ]
        lines.append(
            arm + " " + " ".join(f"{v:.6g}" if v is not None else "NA" for v in values)
        )
    lines += ["", "case arm steps ledger_pass max_active_residual seconds"]
    for case, arms in results.items():
        for arm, r in arms.items():
            ledger = r["photons"]["ledger"]
            lines.append(
                f"{case} {arm} {r['steps']} {ledger['passed']} {ledger['max_step_transported_residual']:.6g} {r['timing']['seconds']:.2f}"
            )
    lines += [
        "",
        "comparison mean_MAE max_abs_volume_pp max_abs_response_pp PS_5pct undefined missed false",
    ]
    for name, p in comparisons.items():
        lines.append(
            f"{name} {p['mean_MAE_xHI']:.6g} {p['max_abs_delta_volume_pp']:.6g} "
            f"{p['max_abs_delta_volume_response_pp']:.6g} {p['power_5pct_passed']}/{p['fields']} "
            f"{p['power_undefined']} {p['missed_islands']} {p['false_islands']}"
        )
    lines += [
        "",
        "C=2 tests sensitivity only. Spatial tests use the same archived inputs. Time tests hold the source cadence fixed.",
        "Archive audit only."
        if identity["audit_only"]
        else "Missing controls: " + (", ".join(waiting) or "none"),
    ]
    runner._write_json(root / "summary.json", report)
    temp = root / "overview.tmp"
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(root / "overview.txt")
