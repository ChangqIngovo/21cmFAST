"""Freeze path-dependent native forecasts and score them on path-matched angular references."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from . import final_teacher_check as teacher
from . import island_path_forecast as serving
from . import island_v3_epochs as epochs
from . import island_v3_study as study

PERIODS = (8, 12, 16)
MODES = ("parent_phase", "finite_pulse")
COHORTS = {
    "development": epochs.DEVELOPMENT_SEED,
    "development2": 94788029,
    "confirmation": epochs.SEED,
}
Z = 6.5


def _store(output, values, *, arrays=None):
    # Publish only complete files, and never replace a sealed prediction or score.
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    content = {**values, "sha256": teacher._checksum(values)}
    with NamedTemporaryFile(dir=output.parent) as tmp:
        if arrays is None:
            tmp.write(
                (
                    json.dumps(content, sort_keys=True, indent=2, allow_nan=False)
                    + "\n"
                ).encode()
            )
        else:
            np.savez_compressed(
                tmp,
                receipt=json.dumps(content, sort_keys=True, allow_nan=False),
                **arrays,
            )
        tmp.flush()
        os.link(tmp.name, output)


def freeze(
    bundle,
    cohort,
    output,
    *,
    threads=1,
    expected_model_sha256=None,
    candidate=None,
    front_calibration=None,
    expected_front_sha256=None,
):
    """Forecast nominal fields and fixed fluence perturbations, without reading any teacher file."""
    model = serving.load_bundle(
        bundle, expected_model_sha256=expected_model_sha256, candidate=candidate
    )
    if expected_front_sha256 is not None and front_calibration is None:
        raise ValueError("A front receipt digest also requires --front-calibration")
    if front_calibration is not None:
        from .island_front_path_model import attach

        model = attach(
            model, front_calibration, expected_front_sha256=expected_front_sha256
        )
    seed = COHORTS[cohort]
    arrays, records = {}, {}
    for arm in epochs.ARMS:
        s, c = epochs.native(Z, arm, seed=seed)
        for p in PERIODS:
            for mode in MODES:
                key = f"{arm}_{p}_{mode}"
                args = {
                    "periods": p,
                    "redshift": Z,
                    "box_len": epochs.BOX,
                    "threads": threads,
                    "phase_mode": mode,
                }
                start = perf_counter()
                field, audit = serving.forecast(model, s, c, **args)
                elapsed = perf_counter() - start
                curves = [
                    field
                    if factor == 1
                    else serving.forecast(model, s * factor, c, **args)[0]
                    for factor in (0.999, 0.99999, 1.0, 1.00001, 1.001)
                ]
                arrays[key] = field
                records[key] = {
                    "arm": arm,
                    "periods": p,
                    "phase_mode": mode,
                    "source_sha256": teacher._digest(s),
                    "capacity_sha256": teacher._digest(c),
                    "field_sha256": teacher._digest(field),
                    "audit": audit,
                    "seconds": elapsed,
                    "response": study.response_metrics(curves),
                }
        if not np.array_equal(
            arrays[f"{arm}_8_parent_phase"], arrays[f"{arm}_8_finite_pulse"]
        ):
            raise ValueError("Finite-pulse correction changed the 8L control")
    _store(
        output,
        {
            "schema": "neutral-path-forecast-v1",
            "cohort": cohort,
            "seed": seed,
            "coefficients_sha256": model["model_sha256"],
            "bundle_sha256": model["bundle_sha256"],
            "source_sha256": model["extended_source_sha256"],
            "training_periods": 8,
            "parent_commit": serving.PARENT_COMMIT,
            "records": records,
        },
        arrays=arrays,
    )


def _read_predictions(path):
    with np.load(path, allow_pickle=False) as archive:
        state = json.loads(str(archive["receipt"]))
        seal = state.pop("sha256")
        if (
            seal != teacher._checksum(state)
            or state["schema"] != "neutral-path-forecast-v1"
            or state["seed"] != COHORTS[state["cohort"]]
        ):
            raise ValueError("Inconsistent frozen path-forecast receipt")
        expected = {
            f"{arm}_{p}_{mode}"
            for arm in epochs.ARMS
            for p in PERIODS
            for mode in MODES
        }
        if set(state["records"]) != expected or set(archive.files) != expected | {
            "receipt"
        }:
            raise ValueError("Incomplete frozen path forecast")
        fields = {key: archive[key] for key in expected}
    for key, field in fields.items():
        if teacher._digest(field) != state["records"][key]["field_sha256"]:
            raise ValueError("Frozen xHI field changed after its forecast")
    return state, fields, seal


def _teacher(fine, coarse, epoch_root, cohort, arm, p, directions, s, c):
    seed = COHORTS[cohort]
    root = fine if directions == 1536 else coarse
    ident = {
        "seed": seed,
        "arm": arm,
        "box": epochs.BOX,
        "periods": p,
        "directions": directions,
        "doses": 32,
    }
    if cohort == "development2":
        path = root / f"seed{seed}" / arm / f"path{p}" / "checkpoint.npz"
        ident.update(
            redshift=Z,
            source_sha256=teacher._digest(s),
            capacity_sha256=teacher._digest(c),
            purpose="additional development draw",
        )
    else:
        ident.update(z=Z, s=teacher._digest(s), c=teacher._digest(c))
        if p == 8:
            path = epoch_root / f"z{Z:g}_{arm}" / f"d{directions}" / "checkpoint.npz"
        else:
            label = "controlled" if cohort == "development" else "controlled_confirm"
            path = root / label / arm / f"path{p}" / "checkpoint.npz"
            ident.update(experiment="domain_length", cohort=label)
    with np.load(path, allow_pickle=False) as archive:
        state = json.loads(str(archive["state"]))
        ions = archive["ions"]
    checksum = state.pop("checksum")
    identity = dict(state["identity"])
    if "experiment" in ident:
        kernel = identity.pop("kernel")
        if (
            kernel["source_sha256"]
            != teacher.solver.build_identity(source_cube_periods=p)["source_sha256"]
        ):
            raise ValueError("Unexpected finite-domain teacher kernel")
    if (
        state["completed"] != 32
        or identity != ident
        or teacher._checksum(state) != checksum
        or state["ions_sha256"] != teacher._digest(ions)
        or ions.shape != c.shape
        or not np.isfinite(ions).all()
        or np.any((ions < 0) | (ions > c))
    ):
        raise ValueError(
            f"Invalid path-matched {directions}-direction reference at {path}"
        )
    escaped, pending = state["escaped"], state["pending"]
    absorbed = float(ions.sum(dtype=np.longdouble))
    emitted = float(s.sum(dtype=np.longdouble))
    remaining = escaped + pending
    residual = abs(emitted - absorbed - remaining) / emitted
    if (
        not np.isfinite([escaped, pending, residual]).all()
        or min(escaped, pending) < 0
        or residual > 2e-10
    ):
        raise ValueError(f"Path-matched photon ledger failed at {path}")
    return 1 - ions / c, {
        "checkpoint_sha256": checksum,
        "identity": state["identity"],
        "absorbed": absorbed,
        "emitted": emitted,
        "escaped": escaped,
        "pending": pending,
        "unabsorbed": remaining,
        "relative_photon_residual": residual,
    }


def _contrast(dense, diffuse):
    row = {}
    for field, key in (("volume", "mean_xhi"), ("mass", "mass_xhi")):
        ref = "reference_xhi" if field == "volume" else "reference_mass_xhi"
        target = 100 * (dense[ref] - diffuse[ref])
        response = 100 * (dense[key] - diffuse[key])
        row[field] = {
            "dense_minus_diffuse_pp": response,
            "reference_pp": target,
            "error_pp": response - target,
            "pass": bool(
                abs(response - target) <= 1
                and (abs(target) < 1 or np.sign(response) == np.sign(target))
            ),
        }
    row["pass"] = row["volume"]["pass"] and row["mass"]["pass"]
    return row


def score(predictions, output, *, fine_root, coarse_root, epoch_root):
    """Validate precomputed fields against 384 and 1536 directions at the forecast path."""
    state, fields, seal = _read_predictions(predictions)
    cohort = state["cohort"]
    rows = []
    ledgers = {}
    contrasts = []
    for p in PERIODS:
        by_mode = {k: [] for k in ("fixed_8L", *MODES)}
        for arm in epochs.ARMS:
            s, c = epochs.native(Z, arm, seed=state["seed"])
            truth, lg = _teacher(
                fine_root, coarse_root, epoch_root, cohort, arm, p, 1536, s, c
            )
            coarse, lc = _teacher(
                fine_root, coarse_root, epoch_root, cohort, arm, p, 384, s, c
            )
            ledgers[f"{arm}_{p}"] = {"1536": lg, "384": lc}
            for mode, paired in by_mode.items():
                key = (
                    f"{arm}_8_parent_phase"
                    if mode == "fixed_8L"
                    else f"{arm}_{p}_{mode}"
                )
                record = state["records"][key]
                if (record["source_sha256"], record["capacity_sha256"]) != (
                    teacher._digest(s),
                    teacher._digest(c),
                ):
                    raise ValueError("Forecast input differs from the native teacher")
                row = study.assess(
                    fields[key],
                    truth,
                    coarse,
                    s,
                    c,
                    Z,
                    epochs.BOX,
                    record["audit"],
                    lg["unabsorbed"],
                )
                row.update(
                    arm=arm,
                    mode=mode,
                    reference_periods=p,
                    forecast_periods=record["periods"],
                    seconds=record["seconds"],
                    audit=record["audit"],
                    field_sha256=record["field_sha256"],
                    fine_sha256=teacher._digest(truth),
                    coarse_sha256=teacher._digest(coarse),
                    response=record["response"],
                )
                paired.append(row)
                rows.append(row)
        for mode, pair in by_mode.items():
            contrasts.append(dict(periods=p, mode=mode, **_contrast(*pair)))
    result = {
        "schema": "neutral-path-score-v1",
        "scorer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cohort": cohort,
        "seed": state["seed"],
        "parent_commit": state["parent_commit"],
        "training_periods": 8,
        "forecast_sha256": seal,
        "coefficients_sha256": state["coefficients_sha256"],
        "source_sha256": state["source_sha256"],
        "paths": list(PERIODS),
        "ledgers": ledgers,
        "rows": rows,
        "contrasts": contrasts,
    }
    _store(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    f = commands.add_parser("freeze")
    f.add_argument("--bundle", type=Path, required=True)
    f.add_argument("--cohort", choices=COHORTS, required=True)
    f.add_argument("--front-calibration", type=Path)
    f.add_argument("--expected-front-sha256")
    f.add_argument("--expected-model-sha256")
    f.add_argument("--candidate", choices=["monotone_surrogate"])
    f.add_argument("--threads", type=int, default=1)
    v = commands.add_parser("score")
    v.add_argument("--predictions", type=Path, required=True)
    for flag in ("epoch-root", "fine-root", "coarse-root"):
        v.add_argument("--" + flag, type=Path, required=True)
    for p in (f, v):
        p.add_argument("--output", type=Path, required=True)
    options = vars(parser.parse_args())
    (freeze if options.pop("command") == "freeze" else score)(**options)
