"""Run the fluence, photon inventory, morphology and spectrum validation in independent cohorts."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from research.pc_transfer_emulator.validated.run import archive, write

from . import island_context_model as released
from . import island_emulator as legacy
from . import island_multifidelity_data as data
from . import island_v3_epochs as epochs
from . import island_v3_study as study
from .final_teacher_check import _checksum, _digest
from .island_pilot import _draw

GEOMETRY = {"redshift": 6.5, "box_len": 32.0}
BASELINE = "released_angular_context"
TRAINING_DOSES = (24, 28, 30, 31)


def _signed(path, obj):
    write(path, {**obj, "sha256": _checksum(obj)})


def _read(path):
    obj = json.loads(path.read_text())
    if obj.pop("sha256") != _checksum(obj):
        raise ValueError(f"Corrupt validation receipt at {path}")
    return obj


def _sources():
    source = Path(__file__).resolve()
    directory = source.parent
    names = [
        *study.MODELS.values(),
        "island_v3_study",
        "island_v3_pilot",
        "island_multifidelity_data",
        "island_escape_budget",
        "island_context_model",
        "island_v3_epochs",
        "island_emulator",
        "island_score",
        "final_teacher_check",
    ]
    modules = [directory / (s + ".py") for s in names]
    modules.extend(sorted(directory.glob("island*.cpp")))
    modules.extend(sorted(directory.glob("island*.hpp")))
    native = directory.parents[1] / "pc_analytic_emulator"
    modules.extend(
        sorted((native / "late_campaign/neural_runtime").glob("native_angle*"))
    )
    modules.extend(
        [
            native / "exposure_features.py",
            native / "late_candidate.py",
            directory.parent / "source_limited.py",
            directory.parent / "budget_match/spectra.py",
            directory.parents[1] / "pc_field_emulator/evaluation.py",
            directory.parents[1] / "pc_matched/rt.py",
            native / "late_campaign/neural_runtime/encoder.py",
            native / "late_campaign/neural_runtime/exposure_cache.py",
        ]
    )
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in modules
        if p.is_file()
    }


@lru_cache(maxsize=1)
def _baseline():
    return json.loads(
        Path(__file__)
        .with_name("verification")
        .joinpath("island_revision_N16", "forecast.json")
        .read_text()
    )["model"]


def _previous(s, c, threads):
    p, r = legacy.frozen(s, c, threads=threads, **GEOMETRY)
    return released.predict(_baseline(), s, c, p, r, **GEOMETRY)


def evaluate(models, inputs, work, threads, *, compare_old=True):
    """Score only the supplied fields; time new input after initializing kernels on another field."""
    rows = {name: [] for name in models}
    if compare_old:
        rows[BASELINE] = []
    for i, (seed, s, c, _, _, fine, coarse) in enumerate(inputs):
        inventory = data.ledger(work, seed)
        methods = list(rows)
        if i % 2:
            methods.reverse()
        timings = {}
        for name in methods:
            start = perf_counter()
            if name == BASELINE:
                prediction, audit = _previous(s, c, threads)
            else:
                prediction, audit = study.predict_native(
                    name, models[name], s, c, threads=threads, **GEOMETRY
                )
            timings[name] = (prediction, audit, perf_counter() - start)
        for name, model_rows in rows.items():
            prediction, audit, elapsed = timings[name]
            row = study.assess(
                prediction,
                fine,
                coarse,
                s,
                c,
                GEOMETRY["redshift"],
                GEOMETRY["box_len"],
                audit,
                inventory["unabsorbed"],
            )
            row.update(
                seed=seed,
                field_sha256=_digest(prediction),
                fine_sha256=_digest(fine),
                source_sha256=_digest(s),
                seconds=elapsed,
                reference_escaped_per_H=inventory["escaped"] / inventory["atoms"],
                reference_pending_per_H=inventory["pending"] / inventory["atoms"],
            )
            if name != BASELINE:
                row["response"] = study.response_check(
                    name, models[name], s, c, threads=threads, **GEOMETRY
                )
            model_rows.append(row)
    if compare_old:
        base = {r["seed"]: r["seconds"] for r in rows[BASELINE]}
        for fields in rows.values():
            for r in fields:
                r["relative_runtime"] = r["seconds"] / base[r["seed"]]
    return rows


def summarize(rows):
    """Summarize all fields with per-field gates and timing relative to the released model."""
    baseline = {r["seed"]: r["seconds"] for r in rows.get(BASELINE, ())}
    summary = {}
    for name, fields in rows.items():

        def total(key, fields=fields):
            return sum(r["islands"][key] for r in fields)

        ratio = [
            r["seconds"] / baseline[r["seed"]] for r in fields if r["seed"] in baseline
        ]
        scientific = all(r["scientific_pass"] for r in fields)
        response = (
            all(r["response"]["pass"] for r in fields)
            if all("response" in r for r in fields)
            else None
        )
        relative = float(np.median(ratio)) if ratio else None
        summary[name] = {
            "fields": len(fields),
            "all_scientific": scientific,
            "all_response": response,
            "quality_by_field": [r["scientific_pass"] for r in fields],
            "passing_fields": sum(r["scientific_pass"] for r in fields),
            "all_gates": {
                k: all(r["gates"][k] for r in fields) for k in fields[0]["gates"]
            },
            "stable_recovered": total("stable_teacher_islands_recovered"),
            "stable_total": total("stable_teacher_islands"),
            "false_islands": total("false_islands"),
            "worst_raw_power": max(
                (
                    r["power"]["raw_max"]
                    for r in fields
                    if r["power"]["raw_max"] is not None
                ),
                default=None,
            ),
            "worst_normalized_power": max(
                (
                    r["power"]["normalized_max"]
                    for r in fields
                    if r["power"]["normalized_max"] is not None
                ),
                default=None,
            ),
            "min_precision": min(
                (
                    r["mask"]["precision"]
                    for r in fields
                    if r["mask"]["precision"] is not None
                ),
                default=None,
            ),
            "min_recall": min(
                (
                    r["mask"]["recall"]
                    for r in fields
                    if r["mask"]["recall"] is not None
                ),
                default=None,
            ),
            "mean_mae": float(np.mean([r["mae"] for r in fields])),
            "max_grid_abs_error": max(r["worst_grid"]["abs_delta"] for r in fields),
            "worst_field_p99_abs_error": max(r["p99_abs_delta_xhi"] for r in fields),
            "grids_abs_error_gt_0p1": sum(r["grids_abs_delta_gt_0p1"] for r in fields),
            "max_abs_volume_bias_pp": 100
            * max(abs(r["mean_xhi"] - r["reference_xhi"]) for r in fields),
            "max_abs_mass_bias_pp": 100
            * max(abs(r["mass_xhi"] - r["reference_mass_xhi"]) for r in fields),
            "min_shell_cross_correlation": min(
                (
                    entry["cross_correlation"]
                    for r in fields
                    for entry in r["power"]["bins"]
                    if entry["cross_correlation"] is not None
                ),
                default=None,
            ),
            "worst_reserve_rel": max(
                (
                    abs(r["reserve_relative_error"])
                    for r in fields
                    if r["reserve_relative_error"] is not None
                ),
                default=None,
            ),
            "worst_abs_reserve_per_H": max(
                abs(r["reserve_error_per_H"]) for r in fields
            ),
            "max_ledger_residual": max(r["relative_photon_residual"] for r in fields),
            "median_seconds": float(np.median([r["seconds"] for r in fields])),
            "relative_runtime": relative,
            "all_targets_measured_and_passed": bool(
                scientific and response and relative is not None and relative <= 1.0
            ),
        }
    return summary


def develop(work, out, threads, *, lock=False, epoch_development=None):
    """Fit on four 1536-direction training fields and select on two separate fields."""
    if (out / "forecast.json").exists():
        raise FileExistsError(
            "This output has locked coefficients. Use a separate development directory."
        )
    if lock and epoch_development is None:
        raise ValueError("Locking requires the independent development epoch set")
    train = [data.sample(work, seed, threads) for seed in data.TRAIN]
    traces = []
    for seed in data.TRAIN:
        trace = []
        for dose in TRAINING_DOSES:
            field, inventory = data.prefix(work, seed, dose)
            trace.append((dose, field, inventory["unabsorbed_per_H"]))
        traces.append(trace)
    models = study.fit_family(
        train, **GEOMETRY, training_seeds=data.TRAIN, extra_exposures=traces
    )
    inputs = [data.sample(work, seed, threads) for seed in data.VALIDATION]
    # Initialize compilation and ray-geometry caches using development inputs only.
    anchor = train[0]
    for name, m in models.items():
        study.predict_native(name, m, anchor[1], anchor[2], threads=threads, **GEOMETRY)
    _previous(anchor[1], anchor[2], threads)
    rows = evaluate(models, inputs, work, threads)
    stress = (
        {
            n: _epoch_evaluation(
                n, m, epoch_development, threads, epochs.DEVELOPMENT_SEED
            )
            for n, m in models.items()
        }
        if epoch_development is not None
        else {}
    )
    name = study.choose_validation(
        {n: rows[n] for n in models},
        {n: result["rows"] for n, result in stress.items()} if stress else None,
    )
    summary = summarize(rows)
    result = {
        "geometry": GEOMETRY,
        "train": list(data.TRAIN),
        "training_prefix_doses": list(TRAINING_DOSES),
        "validation": list(data.VALIDATION),
        "test": list(data.BLIND),
        "confirm": list(data.CONFIRM),
        "selected": name,
        "rows": rows,
        "controlled_development": stress,
        "summary": summary,
    }
    _signed(out / "validation.json", result)
    if lock:
        _signed(
            out / "forecast.json",
            {
                "schema": "island-fluence-v3",
                "name": name,
                "model": models[name],
                "geometry": GEOMETRY,
                "source_sha256": _sources(),
                "validation_sha256": _checksum(result),
            },
        )
    return summary


def locked(out):
    """Verify scientific sources and weights before reading any new blind field."""
    forecast = _read(out / "forecast.json")
    if forecast.get("schema") != "island-fluence-v3":
        raise ValueError("Unknown forecast schema")
    if forecast["source_sha256"] != _sources():
        raise ValueError("Prediction or scoring code changed since model selection")
    if forecast["validation_sha256"] != _checksum(_read(out / "validation.json")):
        raise ValueError("Validation receipt differs from the locked one")
    return forecast["name"], forecast["model"]


def score_cohort(work, out, threads, cohort):
    """Use one locked set of weights on a prospective cohort."""
    name, model = locked(out)
    ids = {"blind": data.BLIND, "confirm": data.CONFIRM, "historical": data.REGRESSION}[
        cohort
    ]
    native, capacity = _draw(data.TRAIN[0])
    _previous(native, capacity, threads)
    study.predict_native(name, model, native, capacity, threads=threads, **GEOMETRY)
    rows = evaluate(
        {name: model}, (data.sample(work, seed, threads) for seed in ids), work, threads
    )
    summary = summarize(rows)
    _signed(
        out / (cohort + ".json"),
        {
            "cohort": cohort,
            "seeds": list(ids),
            "selected": name,
            "coefficients_sha256": _checksum(model),
            "summary": summary,
            "rows": rows,
        },
    )
    return summary


def _epoch_evaluation(name, model, work, threads, seed):
    rows = []
    contrasts = []
    for z, eta in epochs.EPOCHS:
        pair = []
        for arm in epochs.ARMS:
            s, c, fine, coarse, inventory = epochs.read(
                work, z, arm, seed=seed, separate_inventory=True
            )
            start = perf_counter()
            field, audit = study.predict_native(
                name, model, s, c, redshift=z, box_len=epochs.BOX, threads=threads
            )
            elapsed = perf_counter() - start
            row = study.assess(
                field, fine, coarse, s, c, z, epochs.BOX, audit, inventory["unabsorbed"]
            )
            row.update(
                arm=arm,
                source_photons_per_H=eta,
                seconds=elapsed,
                reference_escaped_per_H=float(
                    inventory["escaped"] / c.sum(dtype=np.longdouble)
                ),
                reference_pending_per_H=float(
                    inventory["pending"] / c.sum(dtype=np.longdouble)
                ),
                response=study.response_check(
                    name, model, s, c, redshift=z, box_len=epochs.BOX, threads=threads
                ),
            )
            rows.append(row)
            pair.append(row)

        def contrast(key, pair=pair):
            return 100 * (pair[0][key] - pair[1][key])

        v, m = contrast("mean_xhi"), contrast("mass_xhi")
        rv, rm = contrast("reference_xhi"), contrast("reference_mass_xhi")
        passed = all(
            abs(a - b) <= 1 and (abs(b) < 1 or np.sign(a) == np.sign(b))
            for a, b in ((v, rv), (m, rm))
        )
        contrasts.append(
            {
                "z": z,
                "emitted_per_H": eta,
                "dense_minus_diffuse_volume_pp": v,
                "reference_volume_pp": rv,
                "dense_minus_diffuse_mass_pp": m,
                "reference_mass_pp": rm,
                "pass": bool(passed),
            }
        )
    return {
        "seed": seed,
        "coefficients_sha256": _checksum(model),
        "description": "Independent 8^3 controlled yield and density-weighted source placement; synthetic epochs",
        "selected": name,
        "scientific_pass": all(
            r["scientific_pass"] and r["response"]["pass"] for r in rows
        ),
        "paired_pass": all(r["pass"] for r in contrasts),
        "rows": rows,
        "contrasts": contrasts,
    }


def score_epochs(work, out, threads):
    """Evaluate the controlled test redshifts only after locking the predictor."""
    name, model = locked(out)
    _signed(
        out / "controlled_epochs.json",
        _epoch_evaluation(name, model, work, threads, epochs.SEED),
    )


def serve(bundle, native, output, *, redshift, box_len, threads):
    """Forecast from native source and capacity using the published fitted coefficients."""
    if output.exists():
        raise FileExistsError(output)
    b = json.loads(bundle.read_text())
    if b.get("schema") == "island-fluence-v3":
        seal = b.pop("sha256")
        name = b["name"]
    elif b.get("schema") == "island-fluence-v3-gadi":
        seal = b.pop("checksum")
        name = b["selected"]
    else:
        raise ValueError("Unknown native forecast schema")
    if _checksum(b) != seal:
        raise ValueError("Incompatible inference bundle")
    if b["source_sha256"] != _sources():
        # An 8L bundle from the parent release remains usable in this extension.
        from .island_path_forecast import compatible_parent_sources

        compatible_parent_sources(b["source_sha256"])
    with np.load(native, allow_pickle=False) as f:
        if "s" in f and "c" in f:
            s, c = f["s"], f["c"]
        else:
            s, c = f["source"], f["capacity"]
        for k, actual in (("redshift", redshift), ("box_len", box_len)):
            if k in f and float(f[k]) != actual:
                raise ValueError(f"Supplied {k} does not match native archive")
    field, audit = study.predict_native(
        name, b["model"], s, c, redshift=redshift, box_len=box_len, threads=threads
    )
    archive(
        output,
        xHI=field,
        audit=json.dumps(audit),
        field_sha256=_digest(field),
        model_sha256=_checksum(b["model"]),
        source_sha256=_digest(s),
        capacity_sha256=_digest(c),
        redshift=redshift,
        box_len=box_len,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "stage",
        choices=(
            "develop",
            "lock",
            "blind",
            "confirm",
            "historical",
            "epochs",
            "serve",
        ),
    )
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--native", type=Path)
    cli.add_argument(
        "--epoch-development",
        type=Path,
        help="Controlled training-independent selection fields",
    )
    cli.add_argument("--redshift", type=float, default=6.5)
    cli.add_argument("--box", type=float, default=32.0)
    a = cli.parse_args()
    if a.stage in ("develop", "lock"):
        develop(
            a.work,
            a.output,
            a.threads,
            lock=a.stage == "lock",
            epoch_development=a.epoch_development,
        )
    elif a.stage in ("blind", "confirm", "historical"):
        score_cohort(a.work, a.output, a.threads, a.stage)
    elif a.stage == "epochs":
        score_epochs(a.work, a.output, a.threads)
    elif a.native:
        serve(
            a.work,
            a.native,
            a.output,
            redshift=a.redshift,
            box_len=a.box,
            threads=a.threads,
        )
    else:
        cli.error("--native is required for serve")
