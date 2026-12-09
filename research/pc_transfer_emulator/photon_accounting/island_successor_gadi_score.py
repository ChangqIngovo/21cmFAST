"""Evaluate registered finite-path forecasts on matched 107097 Gadi 384/1536 transports."""

import json
from pathlib import Path
from time import perf_counter

from . import island_teacher_path_audit as path
from . import island_v3_gadi_data as data
from . import island_v3_study as metrics

MODELS = ("fixed_8L", "path_parent", "path_front")
LONG = (12, 16)


def _read_ref(root, arm, p, order, s, c):
    folder = path.case_dir(root, "historical", arm, p, order)
    ident = path._identity("historical", arm, s, c, p, order)
    field, ledger = path._state(folder / "checkpoint.npz", s, c, ident)
    digest = data.teacher._digest(field)
    if (folder / "result.json").exists():
        row = data.read_result(folder / "result.json")
        if row != {"identity": ident, "field_sha256": digest, **ledger}:
            raise ValueError(f"Reference receipt and checkpoint disagree at {folder}")
    return field, ledger, digest


def _focus(study, arm):
    if arm != "rising":
        return {}
    from .island_convergence import _track, load_case_fields
    from .island_refine_worker import FOCUS_CASE

    angular = Path(json.loads((study / "campaign.json").read_text())["angular"])
    fields, _, _ = load_case_fields(study, angular, FOCUS_CASE)
    focal = _track(fields, angular)
    return {k: [r["ijk"] for r in focal[k]["cells"]] for k in ("island", "shell")}


def long_case(study, work, output, fine_root, coarse_root, arm, period, threads):
    """Compare both path-aware forecasts and the unchanged 8L parent on the same fields."""
    from . import island_front_path_model as front
    from . import island_path_forecast as serving
    from . import island_path_forecast_score as sealing

    if arm not in data.ARMS or period not in LONG:
        raise ValueError("Unregistered historical case")
    base = serving.load_bundle(work / "selection.json", candidate="monotone_surrogate")
    overlay = front.attach(base, output / "front.json")
    s, c, _ = path._inputs("historical", study, arm, need_baseline=False)
    s0, _, _ = data.inputs(
        study, work, data.SPLITS["train"][0], data.LATE, data.ARMS[0]
    )
    fine, lg, fine_digest = _read_ref(fine_root, arm, period, 1536, s, c)
    coarse, clg, coarse_digest = _read_ref(coarse_root, arm, period, 384, s, c)
    coords = _focus(study, arm)
    cells = {
        k: [
            {
                "ijk": pt,
                "d1536": float(fine[tuple(pt)]),
                "d384": float(coarse[tuple(pt)]),
            }
            for pt in pts
        ]
        for k, pts in coords.items()
    }
    rows = {}
    for name in MODELS:
        bundle = overlay if name == "path_front" else base
        p = 8 if name == "fixed_8L" else period
        kwargs = {
            "periods": p,
            "phase_mode": "parent_phase",
            "redshift": path.Z,
            "box_len": 256.0,
            "threads": threads,
        }
        serving.forecast(bundle, s0["s"], s0["c"], **kwargs)
        start = perf_counter()
        pred, audit = serving.forecast(bundle, s, c, **kwargs)
        seconds = perf_counter() - start
        curves = [
            pred if f == 1 else serving.forecast(bundle, f * s, c, **kwargs)[0]
            for f in (0.999, 0.99999, 1.0, 1.00001, 1.001)
        ]
        score = metrics.assess(
            pred,
            fine,
            coarse,
            s,
            c,
            path.Z,
            256.0,
            audit,
            lg["escaped"] + lg["pending"],
        )
        rows[name] = {
            "score": score,
            "response": metrics.response_metrics(curves),
            "seconds": seconds,
            "forecast_periods": p,
            "digest": data.teacher._digest(pred),
        }
        for points in cells.values():
            for point in points:
                value = float(pred[tuple(point["ijk"])])
                point[name] = value
                point[name + "_abs_delta"] = abs(value - point["d1536"])
        del curves, pred
    result = {
        "schema": "neutral-long-path-gadi-score-v1",
        "seed": 107097,
        "redshift": path.Z,
        "arm": arm,
        "periods": period,
        "phase_mode": "parent_phase",
        "parent_bundle_sha256": base["bundle_sha256"],
        "front_calibration_sha256": overlay["front_calibration_sha256"],
        "parent_model_sha256": base["model_sha256"],
        "front_model_sha256": overlay["model_sha256"],
        "source_sha256": data.teacher._digest(s),
        "capacity_sha256": data.teacher._digest(c),
        "reference_sha256": fine_digest,
        "coarse_sha256": coarse_digest,
        "reference_inventory": lg,
        "coarse_inventory": clg,
        "inventory_units": "absolute photon count in the native capacity units",
        "methods": rows,
        "focal_regions": cells,
    }
    sealing._store(output / f"path{period}_{arm}.json", result)
    return result


def contrasts(pair):
    """Check both gas-weighted responses and the sign criterion in percentage points."""
    from .island_path_forecast_score import _contrast

    response = {}
    for name in MODELS:
        vals = _contrast(
            pair["rising"]["methods"][name]["score"],
            pair["falling"]["methods"][name]["score"],
        )
        for k in ("volume", "mass"):
            vals[k]["rising_minus_falling_pp"] = vals[k].pop("dense_minus_diffuse_pp")
        response[name] = vals
    return response
