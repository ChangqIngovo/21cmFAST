"""Train, lock on validation, then blind-test revised continuous neutral-island models."""

import argparse
import hashlib
import json
from importlib import import_module
from pathlib import Path

from research.pc_transfer_emulator.validated.run import write

from . import island_emulator as previous
from . import island_generalization as data
from . import island_pilot as pilot
from . import island_revision_decision as decision
from .final_teacher_check import _checksum, _digest
from .island_score import _islands

_MODULES = {
    "angular_context": "island_context_model",
    "patch_model": "island_patch_model",
    "bounded_front": "island_front_model",
}
_RELEASE = "island_weighted"
_REFIT = "island_weighted_refit"
_GEOMETRY = {"box_len": pilot.BOX, "redshift": pilot.REDSHIFT}


def _module(name):
    return import_module(f".{_MODULES[name]}", __package__)


def _sources():
    files = [
        *_MODULES.values(),
        "island_emulator",
        "island_revision_decision",
        "island_revision_pilot",
        "island_generalization",
        "island_pilot",
    ]
    paths = [Path(__file__).with_name(name + ".py") for name in files]
    runtime = Path(__file__).resolve().parents[2] / "pc_analytic_emulator"
    paths.extend(
        (
            runtime / "exposure_features.py",
            runtime / "late_campaign" / "neural_runtime" / "encoder.py",
            runtime / "late_campaign" / "neural_runtime" / "native_angle.cpp",
        )
    )
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def _signed(path, data_):
    write(path, {**data_, "sha256": _checksum(data_)})


def _load(path):
    obj = json.loads(path.read_text())
    digest = obj.pop("sha256")
    if _checksum(obj) != digest:
        raise ValueError(f"Receipt has changed: {path}")
    return obj


def _aggregate(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))

    def peak(key):
        values = [row[key] for row in rows]
        return None if None in values else max(values)

    return {
        "stable_total": sum(r["stable_islands"] for r in rows),
        "stable_recovered": sum(r["recovered_stable"] for r in rows),
        "false_islands": sum(r["false_islands"] for r in rows),
        "unmatched_predictions": sum(r["unmatched_predictions_iou50"] for r in rows),
        "max_raw_power_error": peak("raw_power_max_fractional_error"),
        "max_normalized_power_error": peak("normalized_power_max_fractional_error"),
        "mae": sum(r["mae"] * r["cells"] for r in rows) / sum(r["cells"] for r in rows),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "valid_budget": all(r["relative_photon_residual"] <= 1e-9 for r in rows),
        "max_relative_photon_residual": max(
            r["relative_photon_residual"] for r in rows
        ),
    }


def _evaluate(models, samples):
    by_model = {name: [] for name in models}
    teacher = []
    for seed, s, c, p, reserve, ref, coarse in samples:
        teacher.append({"seed": seed, **pilot._score(coarse, ref, coarse, c)})
        for name, model in models.items():
            if name in _MODULES:
                field, audit = _module(name).predict(
                    model, s, c, p, reserve, **_GEOMETRY
                )
            else:
                variant = "frozen" if name == "frozen" else _RELEASE
                field, audit = previous.predict(
                    model, variant, s, c, p, reserve, **_GEOMETRY
                )
            row = pilot._score(field, ref, coarse, c)
            # The historical baseline and all candidates use identical object matching.
            row.update(
                seed=seed,
                source_sha256=_digest(s),
                capacity_sha256=_digest(c),
                coarse_xhi_sha256=_digest(coarse),
                fine_xhi_sha256=_digest(ref),
                field_sha256=_digest(field),
                relative_photon_residual=audit["relative_photon_residual"],
                by_size=_islands(field > 0.9, ref > 0.9, coarse > 0.9)["by_size"],
            )
            by_model[name].append(row)
    return (
        {name: _aggregate(rows) for name, rows in by_model.items()},
        by_model,
        teacher,
    )


def lock(work, output, threads):
    """Write a model and validation receipt without accessing a blind checkpoint."""
    output.mkdir(parents=True, exist_ok=True)
    if (output / "lock.json").exists():
        raise FileExistsError("This experiment already has a validation lock")
    samples = [data.sample(work, seed, threads) for seed in data.TRAIN]
    release = previous.fit([x for x in samples if x[0] in pilot.TRAIN], **_GEOMETRY)
    models = {
        "frozen": {},
        _RELEASE: release,
        _REFIT: previous.fit(samples, training_seeds=data.TRAIN, **_GEOMETRY),
    }
    for name in decision.CANDIDATES:
        models[name] = _module(name).fit(
            samples, training_seeds=data.TRAIN, **_GEOMETRY
        )
    validation = (data.sample(work, seed, threads) for seed in data.VALIDATION)
    metrics, rows, teachers = _evaluate(models, validation)
    chosen = decision.choose(metrics, _RELEASE)
    names = ("frozen", _RELEASE, _REFIT, chosen)
    _signed(output / "models.json", {k: models[k] for k in names})
    receipt = {
        "origin": "Structured synthetic native inputs and compiled 8L/32-dose transport",
        "geometry": {**_GEOMETRY, "dimension": 16},
        "splits": data.SPLITS,
        "training_pair": [96, 384],
        "validation_pair": [96, 384],
        "blind_pair": [384, 1536],
        "selected": chosen,
        "controls": names[:3],
        "source_sha256": _sources(),
        "models_sha256": _checksum({k: models[k] for k in names}),
        "validation": metrics,
        "rows": rows,
        "teacher_comparison": teachers,
    }
    _signed(output / "lock.json", receipt)
    from .island_revision_report import _signed as sign_forecast

    write(
        output / "forecast.json",
        sign_forecast(
            {
                "schema": "island-revision-forecast-v1",
                "selected_variant": chosen,
                "previous_variant": _RELEASE,
                "model": models[chosen],
                "previous_model": release,
                "training_seeds": data.TRAIN,
                "validation_seeds": data.VALIDATION,
                "validation_sha256": _checksum(receipt),
                "source_sha256": receipt["source_sha256"],
                "shape": list(samples[0][1].shape),
                **_GEOMETRY,
            }
        ),
    )
    return chosen


def blind(work, output, threads):
    """Score the locked model and three controls on every fresh blind seed."""
    receipt = _load(output / "lock.json")
    models = _load(output / "models.json")
    if (
        receipt["source_sha256"] != _sources()
        or _checksum(models) != receipt["models_sha256"]
        or set(models) != {*receipt["controls"], receipt["selected"]}
        or receipt["splits"] != {k: list(v) for k, v in data.SPLITS.items()}
    ):
        raise ValueError(
            "Weights, seed register or source differ from the validation lock"
        )
    samples = (data.sample(work, seed, threads) for seed in data.BLIND)
    metrics, rows, teachers = _evaluate(models, samples)
    result = {
        "origin": receipt["origin"],
        "geometry": receipt["geometry"],
        "splits": data.SPLITS,
        "blind_pair": receipt["blind_pair"],
        "selected": receipt["selected"],
        "model_lock_sha256": _checksum(receipt),
        "source_sha256": receipt["source_sha256"],
        "validation": receipt["validation"],
        "blind": metrics,
        "blind_fields": rows,
        "teacher_comparison": teachers,
        "decision": decision.compare(metrics, receipt["selected"], _RELEASE),
    }
    _signed(output / "blind.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("lock", "blind"))
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--threads", type=int, default=1)
    args = cli.parse_args()
    if args.stage == "lock":
        lock(args.work, args.output, args.threads)
    else:
        blind(args.work, args.output, args.threads)
