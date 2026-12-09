"""Lock the late L256 model, then measure its transfer to independent full histories."""

import json
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from research.pc_transfer_emulator.validated.run import write

from . import island_emulator as old
from . import island_v3_epochs as epochs
from . import island_v3_gadi_data as data
from . import island_v3_study as v3
from .island_prospective import STUDY_CASES, audit_prospective_splits
from .pretraining_audit import SPLITS


def _example(study, work, seed, z, arm, threads, *, with_prior=True):
    fields, sha, ic = data.inputs(study, work, seed, z, arm)
    c, s = fields["c"], fields["s"]
    coarse, _ = data.reference(study, work, seed, z, arm, 384, fields, sha, ic)
    fine, remaining = data.reference(study, work, seed, z, arm, 1536, fields, sha, ic)
    if not with_prior:
        return (seed, s, c, None, None, fine, coarse), remaining, sha, ic
    from .island_study_report import _cached_frozen

    cache = f"seed{seed}_{arm}.npz"
    base, budget = _cached_frozen(
        work / "frozen_cache" / cache,
        s,
        c,
        threads,
        read_only=study / "frozen_cache" / cache,
    )
    return (seed, s, c, base, budget, fine, coarse), remaining, sha, ic


def _training(study, work, threads):
    for seed in SPLITS["train"]:
        for arm in data.ARMS:
            sample, _, sha, ic = _example(study, work, seed, data.LATE, arm, threads)
            yield (
                sample,
                data.training_prefixes(work, seed, arm, sample[1], sample[2], sha, ic),
            )


def _run(name, model, s, c, z, threads):
    return v3.predict_native(
        name, model, s, c, redshift=z, box_len=256.0, threads=threads
    )


def _resource_use(start):
    return {
        "wall_seconds": perf_counter() - start,
        "worker_peak_rss_MiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / 1024,
    }


def _frontier_error(exc):
    return isinstance(exc, MemoryError) or str(exc) in {
        "Grey exposure frontier failed with status 2",
        "Grey exposure frontier failed with status 3",
    }


def fit_candidate(study, work, name, threads):
    """Independently checkpoint each candidate fit and the incumbent benchmark weights."""
    start = perf_counter()
    error = None
    if name == "incumbent":
        from . import island_context_model
        from .island_study_report import _samples

        # The original 96/384 incumbent training path caches frozen predictions.
        model = island_context_model.fit(
            (
                row
                for _, row, _ in _samples(
                    study, "train", threads, cache_dir=work / "frozen_cache"
                )
            ),
            redshift=data.LATE,
            box_len=256.0,
            training_seeds=SPLITS["train"],
        )
    else:
        try:
            samples, traces = zip(*_training(study, work, threads), strict=True)
            family = v3.fit_family(
                samples,
                extra_exposures=traces,
                redshift=data.LATE,
                box_len=256.0,
                training_seeds=SPLITS["train"],
                names=(name,),
            )
            model = family[name]
        except (RuntimeError, MemoryError) as exc:
            if not _frontier_error(exc):
                raise
            model, error = None, str(exc) or "MemoryError"
    record = {
        "commit": work.name,
        "candidate": name,
        "model": model,
        "fit_error": error,
        **_resource_use(start),
    }
    write(work / f"fit_{name}.json", data.signed(record))


def _fit_record(work, name):
    fit = data.read_result(work / f"fit_{name}.json")
    if (fit["commit"], fit["candidate"]) != (work.name, name):
        raise ValueError("Candidate fit origin changed")
    return fit


def _validation_result(
    path,
    expected,
    fit,
    s,
    c,
    fine,
    coarse,
    reserve,
    z,
    box,
    threads,
    *,
    warm=None,
    incumbent_seconds=None,
):
    if path.exists():
        result = data.read_result(path)
        if result["identity"] != expected:
            raise ValueError("Saved validation used a different model or input")
        return result
    start = perf_counter()
    error, row = fit.get("fit_error"), None
    if fit["model"] is not None:
        name, model = fit["candidate"], fit["model"]
        stage = "forecast"
        try:
            if warm is not None:
                v3.predict_native(
                    name,
                    model,
                    warm["s"],
                    warm["c"],
                    redshift=z,
                    box_len=box,
                    threads=threads,
                )
            begin = perf_counter()
            field, audit = v3.predict_native(
                name, model, s, c, redshift=z, box_len=box, threads=threads
            )
            elapsed = perf_counter() - begin
            stage = "score"
            row = v3.assess(field, fine, coarse, s, c, z, box, audit, reserve)
            row["seconds"] = elapsed
            if incumbent_seconds is not None:
                row["incumbent_seconds"] = incumbent_seconds
                row["relative_runtime"] = elapsed / incumbent_seconds
            stage = "fluence response"
            row["response"] = v3.response_check(
                name, model, s, c, redshift=z, box_len=box, threads=threads
            )
        except (ValueError, RuntimeError, MemoryError) as exc:
            unsupported = (
                isinstance(exc, ValueError) and box == epochs.BOX and stage != "score"
            )
            if not (unsupported or _frontier_error(exc)):
                raise
            error, row = f"{stage}: {str(exc) or type(exc).__name__}", None
    result = {
        "identity": expected,
        "score": row,
        "failure": error,
        **_resource_use(start),
    }
    write(path, data.signed(result))
    return result


def _benchmark_incumbent(work, seed, arm, fields, warm, native, threads):
    s, c = fields
    fit = _fit_record(work, "incumbent")
    ident = {
        "fit_sha256": data.teacher._checksum(fit),
        "native_sha256": native,
        "threads": threads,
        "seed": seed,
        "arm": arm,
    }
    path = work / f"bench_{seed}_{arm}.json"
    if path.exists():
        record = data.read_result(path)
        if (
            record["identity"] != ident
            or not np.isfinite(record["seconds"])
            or record["seconds"] <= 0
        ):
            raise ValueError("Inconsistent validation runtime benchmark")
        return record["seconds"], ident["fit_sha256"]
    _previous(fit["model"], warm["s"], warm["c"], threads)
    start = perf_counter()
    _previous(fit["model"], s, c, threads)
    elapsed = perf_counter() - start
    write(path, data.signed({"identity": ident, "seconds": elapsed}))
    return elapsed, ident["fit_sha256"]


def validate_arm(study, work, seed, arm, threads):
    """Evaluate the registered candidates on a held-back production-size validation field."""
    if seed not in SPLITS["validation"] or arm not in data.ARMS:
        raise ValueError("Expected a registered selection seed and slope")
    (_, s, c, _, _, fine, coarse), reserve, native, ic = _example(
        study, work, seed, data.LATE, arm, threads, with_prior=False
    )
    warm, _, _ = data.inputs(study, work, SPLITS["train"][0], data.LATE, data.ARMS[0])
    old_seconds, baseline_sha = _benchmark_incumbent(
        work, seed, arm, (s, c), warm, native, threads
    )
    rows = {}
    for name in v3.MODELS:
        fit = _fit_record(work, name)
        expected = {
            "seed": seed,
            "slope": arm,
            "native_sha256": native,
            "ic_sha256": ic,
            "incumbent_fit_sha256": baseline_sha,
            "threads": threads,
            "candidate": name,
            "fit_sha256": data.teacher._checksum(fit),
        }
        path = work / f"validation_{seed}_{arm}_{name}.json"
        rows[name] = _validation_result(
            path,
            expected,
            fit,
            s,
            c,
            fine,
            coarse,
            reserve,
            data.LATE,
            256.0,
            threads,
            warm=warm,
            incumbent_seconds=old_seconds,
        )
    write(work / f"validate_{seed}_{arm}.json", data.signed({"results": rows}))


def validate_controlled(work, arm, threads):
    """Run the independent seven-epoch N8 *development* source-placement trial."""
    if arm not in epochs.ARMS:
        raise ValueError("Unknown controlled development source placement")
    seed = epochs.DEVELOPMENT_SEED
    manifest = json.loads((work / "campaign.json").read_text())
    supplied = manifest.get("controlled_development_reference")
    references = (
        Path(supplied) if supplied else work / "controlled_development" / str(seed)
    )
    out = work / "controlled_scores"
    rows = {name: [] for name in v3.MODELS}
    fits = {name: _fit_record(work, name) for name in v3.MODELS}
    for z, _ in epochs.EPOCHS:
        if not supplied:
            epochs.prepare(references, z, arm, threads, seed=seed)
        s, c, fine, coarse, reserve = epochs.read(references, z, arm, seed=seed)
        ident = {
            "seed": seed,
            "z": z,
            "arm": arm,
            "source_sha256": data.teacher._digest(s),
            "capacity_sha256": data.teacher._digest(c),
            "fine_sha256": data.teacher._digest(fine),
            "coarse_sha256": data.teacher._digest(coarse),
            "reference_unabsorbed": reserve,
        }
        for name, fit in fits.items():
            expected = {
                **ident,
                "candidate": name,
                "fit_sha256": data.teacher._checksum(fit),
            }
            path = out / f"validation_{seed}_z{z:g}_{arm}_{name}.json"
            result = _validation_result(
                path, expected, fit, s, c, fine, coarse, reserve, z, epochs.BOX, threads
            )
            rows[name].append(result)
    write(
        work / f"controlled_{arm}.json",
        data.signed({"seed": seed, "arm": arm, "results": rows}),
    )


def _controlled_rows(work, family, excluded):
    rows = {name: [] for name in family}
    seed = epochs.DEVELOPMENT_SEED
    for arm in epochs.ARMS:
        report = data.read_result(work / f"controlled_{arm}.json")
        if (report["seed"], report["arm"]) != (seed, arm) or set(
            report["results"]
        ) != set(family):
            raise ValueError("Unexpected controlled development receipt")
        for name, fit in family.items():
            results = report["results"][name]
            for (z, _), result in zip(epochs.EPOCHS, results, strict=True):
                who = result["identity"]
                if (
                    who["seed"],
                    who["arm"],
                    who["z"],
                    who["candidate"],
                    who["fit_sha256"],
                ) != (seed, arm, z, name, data.teacher._checksum(fit)):
                    raise ValueError(
                        "Controlled validation and model lock fingerprints disagree"
                    )
                if result["score"] is None:
                    excluded.setdefault(name, []).append(
                        {"seed": seed, "arm": arm, "z": z, "error": result["failure"]}
                    )
                else:
                    rows[name].append(
                        {**result["score"], "seed": seed, "arm": arm, "z": z}
                    )
    return rows


def lock_model(study, work, threads):
    """Lock selection before opening any outcome that belongs to a test seed."""
    from .island_v3_pilot import _sources

    split = audit_prospective_splits(study, STUDY_CASES, audit_directory=work)
    split.pop("metrics", None)
    family = {name: _fit_record(work, name) for name in v3.MODELS}
    baseline = _fit_record(work, "incumbent")
    baseline_sha = data.teacher._checksum(baseline)
    rows = {name: [] for name in family}
    excluded = {}
    for seed in SPLITS["validation"]:
        for arm in data.ARMS:
            results = data.read_result(work / f"validate_{seed}_{arm}.json")["results"]
            if set(results) != set(family):
                raise ValueError("Validation is missing a declared candidate")
            for name, fit in family.items():
                result = results[name]
                ident = result["identity"]
                if (
                    ident["seed"],
                    ident["slope"],
                    ident["candidate"],
                    ident["fit_sha256"],
                    ident["incumbent_fit_sha256"],
                ) != (seed, arm, name, data.teacher._checksum(fit), baseline_sha):
                    raise ValueError(
                        "Validation belongs to different inputs or weights"
                    )
                if result["score"] is None:
                    excluded.setdefault(name, []).append(
                        {"seed": seed, "slope": arm, "error": result["failure"]}
                    )
                else:
                    rows[name].append({**result["score"], "seed": seed, "slope": arm})
    transfer = _controlled_rows(work, family, excluded)
    eligible = {name: values for name, values in rows.items() if name not in excluded}
    if not eligible:
        raise RuntimeError(
            f"No candidate completed the registered validation fields: {excluded}"
        )
    name = v3.choose_validation(
        eligible, transfer_rows={name: transfer[name] for name in eligible}
    )
    holdout_ics = {
        data.inputs(study, work, seed, data.LATE, arm)[2]
        for seed in (*data.DEVELOPMENT, *SPLITS["blind"])
        for arm in data.ARMS
    }
    if len(holdout_ics) != len(data.DEVELOPMENT) + len(SPLITS["blind"]):
        raise ValueError("Distinct old seeds must use distinct initial conditions")
    write(
        work / "selection.json",
        data.signed(
            {
                "schema": "island-fluence-v3-gadi",
                "source_sha256": _sources(),
                "selected": name,
                "model": family[name]["model"],
                "training_seeds": list(SPLITS["train"]),
                "validation_seeds": list(SPLITS["validation"]),
                "reserved_original_ics": sorted(holdout_ics),
                "split_audit": split,
                "validation": rows,
                "controlled_development_seed": epochs.DEVELOPMENT_SEED,
                "controlled_validation": transfer,
                "ineligible": excluded,
                "incumbent": baseline["model"],
                "redshift": data.LATE,
                "box_len": 256.0,
                "commit": work.name,
            }
        ),
    )


def _mean(x, c):
    return {"volume": float(x.mean()), "mass": float(np.average(x, weights=c))}


def _forecast(study, work, seed, z, arm, threads):
    selected = data.read_result(work / "selection.json")
    name, model = selected["selected"], selected["model"]
    fields, sha, ic = data.inputs(study, work, seed, z, arm)
    s, c = fields["s"], fields["c"]
    record = {
        "seed": seed,
        "z": z,
        "slope": arm,
        "native_sha256": sha,
        "ic_sha256": ic,
        "selection_sha256": data.teacher._checksum(selected),
        "dimension": list(c.shape),
    }
    if seed in data.HISTORY_SEEDS:
        if ic in selected["reserved_original_ics"]:
            raise ValueError("Prospective history overlaps an original IC")
        for other in data.HISTORY_SEEDS:
            other_ready = work / "original" / str(other) / "fid_flat" / "ready.json"
            if (
                other != seed
                and other_ready.is_file()
                and data.read_result(other_ready)["ic"] == ic
            ):
                raise ValueError(
                    "Distinct history seeds have identical initial conditions"
                )
    start = perf_counter()
    # The selected predictor decides whether it supports this redshift; no metadata override.
    try:
        field, audit = _run(name, model, s, c, z, threads)
    except (ValueError, RuntimeError, MemoryError) as error:
        if not _frontier_error(error) and (
            not isinstance(error, ValueError) or z == data.LATE
        ):
            raise
        return (
            fields,
            None,
            None,
            {**record, "model_supported": False, "error": str(error)},
        )
    elapsed = perf_counter() - start
    if (
        field.shape != c.shape
        or not np.isfinite(field).all()
        or np.any(field < 0.0)
        or np.any(field > 1.0)
    ):
        raise ValueError("Invalid predicted neutral field")
    record.update(
        model_supported=True,
        prediction_seconds=elapsed,
        predicted=_mean(field, c),
        relative_photon_residual=audit["relative_photon_residual"],
    )
    for key in (
        "encoder_threads",
        "frontier_packets",
        "redshift_extrapolation",
        "geometry_extrapolation",
    ):
        if key in audit:
            record[key] = audit[key]
    record["worker_peak_rss_MiB"] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    )
    return fields, field, audit, record


def _previous(model, s, c, threads):
    from . import island_context_model as incumbent

    p, r = old.frozen(s, c, redshift=data.LATE, box_len=256.0, threads=threads)
    return incumbent.predict(model, s, c, p, r, redshift=data.LATE, box_len=256.0)


def evaluate(study, work, seed, z, threads, *, with_reference):
    """Evaluate both source slopes on a single coeval and retain independent gates."""
    mode = "score" if with_reference else "screen"
    dest = work / f"{mode}_seed{seed}_z{z:g}.json"
    selection = data.read_result(work / "selection.json")
    rows = {}
    if with_reference and z == data.LATE:
        # Warm both algorithms on an entirely separate source realization. Measure
        # the first forecast on each real test field, before its perturbation trial.
        warm, _, _ = data.inputs(study, work, SPLITS["train"][0], z, data.ARMS[0])
        _previous(selection["incumbent"], warm["s"], warm["c"], threads)
        _run(
            selection["selected"], selection["model"], warm["s"], warm["c"], z, threads
        )
    for arm in data.ARMS:
        inputs, f, audit, row = _forecast(study, work, seed, z, arm, threads)
        s, c = inputs["s"], inputs["c"]
        if with_reference:
            args = (study, work, seed, z, arm)
            identity = (inputs, row["native_sha256"], row["ic_sha256"])
            low, _ = data.reference(*args, 384, *identity)
            high, unabsorbed = data.reference(*args, 1536, *identity)
            row.update(reference=_mean(high, c), reference_unabsorbed=unabsorbed)
            if f is not None:
                row["score"] = v3.assess(
                    f, high, low, s, c, z, 256.0, audit, unabsorbed
                )
        if f is not None:
            if with_reference and z == data.LATE:
                start = perf_counter()
                _previous(selection["incumbent"], s, c, threads)
                old_seconds = perf_counter() - start
                row["runtime"] = {
                    "threads": threads,
                    "selected_seconds": row["prediction_seconds"],
                    "incumbent_seconds": old_seconds,
                    "selected_over_incumbent": row["prediction_seconds"] / old_seconds,
                }
            row["response"] = v3.response_check(
                selection["selected"],
                selection["model"],
                s,
                c,
                redshift=z,
                box_len=256.0,
                threads=threads,
            )
        rows[arm] = row
    if rows[data.ARMS[0]]["ic_sha256"] != rows[data.ARMS[1]]["ic_sha256"]:
        raise ValueError("Mismatched initial conditions for paired escape fractions")
    slopes = {}
    for side in ("predicted", "reference"):
        if all(side in r for r in rows.values()):
            slopes[side] = {
                k: 100.0 * (rows["rising"][side][k] - rows["falling"][side][k])
                for k in ("volume", "mass")
            }
    if "predicted" in slopes and "reference" in slopes:
        slopes["within_one_pp"] = all(
            abs(slopes["predicted"][k] - x) <= 1.0
            and (abs(x) < 1.0 or np.sign(slopes["predicted"][k]) == np.sign(x))
            for k, x in slopes["reference"].items()
        )
    write(
        dest,
        data.signed(
            {"seed": seed, "z": z, "scope": mode, "arms": rows, "slopes": slopes}
        ),
    )


def historical_focus(study, work, threads):
    """Compare the selected model and incumbent on the original 96-only island and shell."""
    from .island_convergence import _track, load_case_fields
    from .island_refine_worker import FOCUS_CASE

    selection = data.read_result(work / "selection.json")
    angular = Path(json.loads((study / "campaign.json").read_text())["angular"])
    refs, fields, rows = load_case_fields(study, angular, FOCUS_CASE)
    focus = _track(refs, angular)
    s, c = fields["s"], fields["c"]
    model, audit = _run(
        selection["selected"], selection["model"], s, c, data.LATE, threads
    )
    baseline, _ = _previous(selection["incumbent"], s, c, threads)
    high = rows[1536]
    reserve = (high["boundary_per_H"] + high["pending_per_H"]) * float(
        c.sum(dtype=np.longdouble)
    )
    score = v3.assess(
        model, refs[1536], refs[384], s, c, data.LATE, 256.0, audit, reserve
    )
    regions = {}
    for region in ("island", "shell"):
        coords = [cell["ijk"] for cell in focus[region]["cells"]]
        index = tuple(np.asarray(coords, dtype=np.intp).reshape(-1, 3).T)
        ref = refs[1536][index]
        sources = {
            "d96": refs[96],
            "d384": refs[384],
            "incumbent": baseline,
            "selected": model,
        }
        regions[region] = {
            "values": [
                {
                    "ijk": ijk,
                    "d1536": float(ref[j]),
                    **{
                        name: float(field[tuple(ijk)])
                        for name, field in sources.items()
                    },
                }
                for j, ijk in enumerate(coords)
            ],
            "cells": len(coords),
            "reference_mean_xhi": float(ref.mean()) if ref.size else None,
            "reference_strong_cells": int(np.sum(ref > 0.9)),
            "forecasts": {
                name: {
                    "mean_xhi": float(field[index].mean()) if ref.size else None,
                    "mae_to_1536": float(abs(field[index] - ref).mean())
                    if ref.size
                    else None,
                    "strong_cells": int(np.sum(field[index] > 0.9)),
                }
                for name, field in sources.items()
            },
        }
    record = {
        "cohort": "historical trajectory selected at 96/384",
        "seed": 107097,
        "z": data.LATE,
        "slope": "rising",
        "selection_sha256": data.teacher._checksum(selection),
        "anchor_ijk": focus["anchor_ijk"],
        "regions": regions,
        "score": score,
    }
    write(work / "focus_107097_rising.json", data.signed(record))
