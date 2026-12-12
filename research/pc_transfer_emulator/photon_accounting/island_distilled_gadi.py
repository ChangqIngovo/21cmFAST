"""Fit a native-input emulator and compare it to the frozen front on the L256 archive."""

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np

from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_competition_gadi as competition
from . import island_front_compare as paired
from . import island_front_path_model as front
from . import island_geometry_gadi as geometry
from . import island_history_steps as history
from . import island_path_forecast as legacy
from . import island_pbs_recovery as recovery
from . import island_response_gadi as response
from . import island_sparse_gadi as archived
from . import island_spatial_gadi as spatial
from . import island_successor_gadi as campaign
from . import island_successor_gadi_score as paths
from . import island_v3_gadi_data as data
from . import island_v3_study as scoring
from .island_path_forecast_score import _contrast

WORKER = "research/pc_transfer_emulator/photon_accounting/island_distilled_gadi.pbs"
FACTORS = (0.999, 0.99999, 1.0, 1.00001, 1.001)
REFERENCE = "b18004fcb766cd8507c2e463616b3c2ba0333f3f"
PARENT = "7b3a1233e1df070a58307b20e15219085f856b4d"
METHODS = ("front", "distilled")
TRAIN_EPOCHS = (12.0, 9.0, 7.0, 6.0, 5.0)
TRAIN_SEED = data.SPLITS["train"][0]
Case = tuple[str, int, str, float, int]


def cases(full: bool = True) -> Iterator[Case]:
    """Yield the preregistered independent seeds, epochs, paths and slope arms."""
    for cohort, seed, arm, z in campaign._cases():
        if cohort != "historical" and (full or cohort != "history"):
            yield cohort, seed, arm, z, 8
    if not full:
        return
    for periods in (8, *paths.LONG):
        for arm in data.ARMS:
            yield "historical", 107097, arm, data.LATE, periods


def case_id(case: Case) -> str:
    """Identify a single scored field."""
    cohort, seed, arm, z, periods = case
    return f"{cohort}_{seed}_{arm}_z{z:g}_p{periods}"


def task_id(case: Case) -> str:
    """Group four adjacent coevals per history worker."""
    cohort, seed, arm, z, _ = case
    if cohort == "history":
        return f"{cohort}_{seed}_{arm}_{data.EPOCHS.index(z) // 4}"
    return case_id(case)


def _exposures(
    study: Path,
    work: Path,
    seed: int,
    arm: str,
    fields: dict,
    sha: str,
    ic: str,
    *,
    available_only: bool = False,
) -> Iterator[dict]:
    """Read one authenticated reference and its training-only prefix checkpoints."""
    source, capacity = fields["s"], fields["c"]
    fine, left = data.reference(
        study, work, seed, data.LATE, arm, 1536, fields, sha, ic
    )
    atoms = float(capacity.sum(dtype=np.longdouble))
    prefix_args = {"available_only": True} if available_only else {}
    exposures = data.training_prefixes(
        work, seed, arm, source, capacity, sha, ic, **prefix_args
    )
    for doses, target, reserve in [*exposures, (32, fine, left / atoms)]:
        yield {
            "seed": seed,
            "arm": arm,
            "native_sha": sha,
            "ic": ic,
            "doses": doses,
            "s": source if doses == 32 else source * (doses / 32),
            "c": capacity,
            "xhi": target,
            "unabsorbed_per_H": reserve,
            "redshift": data.LATE,
            "box_len": 256.0,
            "periods": 8,
        }


def _nominal(study, work, seed, arm, fields, sha, ic):
    fine, reserve = data.reference(
        study, work, seed, data.LATE, arm, 1536, fields, sha, ic
    )
    c = fields["c"]
    return {
        "seed": seed,
        "arm": arm,
        "native_sha": sha,
        "ic": ic,
        "doses": 32,
        "s": fields["s"],
        "c": c,
        "xhi": fine,
        "unabsorbed_per_H": float(reserve / c.sum(dtype=np.longdouble)),
        "redshift": data.LATE,
        "box_len": 256.0,
        "periods": 8,
    }


def training(study: Path, work: Path, extra: Path | None = None) -> Iterator[dict]:
    """Read only predeclared training seeds and their signed nominal and partial exposures."""
    for seed in data.SPLITS["train"]:
        for arm in data.ARMS:
            fields, sha, ic = data.inputs(study, work, seed, data.LATE, arm)
            yield from _exposures(study, work, seed, arm, fields, sha, ic)

    if extra is not None:
        for arm in data.ARMS:
            _, _, original_ic = data.inputs(study, work, TRAIN_SEED, data.LATE, arm)
            for z in TRAIN_EPOCHS:
                fields, sha, ic = data.inputs(
                    study, extra, TRAIN_SEED, z, arm, training_epochs=TRAIN_EPOCHS
                )
                if ic != original_ic:
                    raise ValueError(
                        "Multiepoch training field does not match the archived training seed"
                    )
                xhi, left = data.reference(
                    study, extra, TRAIN_SEED, z, arm, 1536, fields, sha, ic
                )
                c = fields["c"]
                yield {
                    "seed": TRAIN_SEED,
                    "arm": arm,
                    "native_sha": sha,
                    "ic": ic,
                    "doses": 32,
                    "s": fields["s"],
                    "c": c,
                    "xhi": xhi,
                    "unabsorbed_per_H": float(left / c.sum(dtype=np.longdouble)),
                    "redshift": z,
                    "box_len": 256.0,
                    "periods": 8,
                }


def _training_jobs(output: Path) -> dict:
    """Map native/transport job names to receipts and dependencies for the training-only seed."""
    tasks = {}
    for sc in ("fid_flat", *(f"fid_{a}" for a in data.ARMS)):
        name = "training_native_" + sc
        tasks[name] = (
            output / "original" / str(TRAIN_SEED) / sc / "ready.json",
            (),
            (sc,),
        )
    for z in TRAIN_EPOCHS:
        for arm in data.ARMS:
            label = data.reference_case(TRAIN_SEED, z, arm, 1536)
            tasks["training_" + label] = (
                output / label / "result.json",
                ("training_native_fid_flat", "training_native_fid_" + arm),
                (z, arm),
            )
    return tasks


def fit(
    study: Path,
    work: Path,
    output: Path,
    *,
    extra: Path | None,
    sample_factory: Callable | None = None,
    training_seeds: tuple | None = None,
) -> None:
    """Fit two native-input predictors on registered coevals and publish one checkpoint."""
    from . import island_distilled_emulator as emulator
    from . import island_distilled_field, island_learned_inventory

    records = []
    samples = sample_factory or partial(training, study, work, extra)

    def field_rows():
        for row in samples():
            record = {
                k: row[k]
                for k in ("seed", "arm", "native_sha", "ic", "doses", "redshift")
            }
            records.append(
                {
                    **record,
                    "xhi_sha256": data.teacher._digest(row["xhi"]),
                    "unabsorbed_per_H": row["unabsorbed_per_H"],
                }
            )
            yield tuple(
                row[k]
                for k in ("seed", "s", "c", "xhi", "redshift", "box_len", "periods")
            )

    seeds = data.SPLITS["train"] if training_seeds is None else training_seeds
    field_model = island_distilled_field.fit(field_rows(), training_seeds=seeds)
    inventory_model = island_learned_inventory.fit(samples(), training_seeds=seeds)
    trained = emulator.package_model(
        field_model,
        inventory_model,
        training={
            "cases": records,
            "direction_count": 1536,
            "seeds": list(seeds),
            "redshifts": sorted({r["redshift"] for r in records}),
        },
    )
    emulator.save(output / "emulator.json", trained)


def _config(output: Path) -> tuple[dict, list[Path]]:
    cfg = data.read_result(output / "campaign.json")
    return cfg, [Path(cfg[k]) for k in ("study", "work", "previous", "fine", "coarse")]


def inputs_for(
    case: Case, study: Path, work: Path, fine_root: Path, coarse_root: Path
) -> tuple:
    """Read matching native inputs, 384/1536 references and historical island coordinates."""
    cohort, seed, arm, z, periods = case
    if cohort != "historical":
        s, c, fine, coarse, remaining, coords, _, ident = paired._gadi_case(
            study, work, seed, arm, z
        )
        if fine is None or coarse is None:
            raise FileNotFoundError(
                f"Paired 384/1536 references missing for {case_id(case)}"
            )
        return s, c, fine, coarse, remaining, coords, ident
    if periods == 8:
        s, c, _, coarse, fine, ledger, coords = archived._references(
            study, fine_root, arm
        )
    else:
        s, c, _ = paths.path._inputs("historical", study, arm, need_baseline=False)
        fine, ledger, _ = paths._read_ref(fine_root, arm, periods, 1536, s, c)
        coarse, _, _ = paths._read_ref(coarse_root, arm, periods, 384, s, c)
        coords = paths._focus(study, arm)
    return s, c, fine, coarse, ledger["escaped"] + ledger["pending"], coords, {}


@dataclass(frozen=True)
class _ScaledPredictor:
    """Pair standalone inference with an optimized same-source perturbation sweep."""

    predict: Callable
    predict_scales: Callable

    def __call__(self, s, c):
        return self.predict(s, c)

    def sweep(self, s, c):
        """Time the first prediction and the full sweep including anchor setup."""
        start = time.perf_counter()
        results = iter(self.predict_scales(s, c, FACTORS))
        first = next(results)
        cold = time.perf_counter() - start
        samples = [first, *results]
        elapsed = time.perf_counter() - start
        if len(samples) != len(FACTORS):
            raise ValueError("Incomplete source multiplier sweep")
        fields = [field for field, _ in samples]
        if any(
            x.shape != c.shape or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1
            for x in fields
        ):
            raise ValueError("Invalid field in source multiplier sweep")
        return samples[FACTORS.index(1.0)], {
            "response": scoring.response_metrics(fields),
            "first_scale": FACTORS[0],
            "cold_wall_seconds": cold,
            "sweep_wall_seconds": elapsed,
            "amortized_wall_seconds": elapsed / len(samples),
        }


def score_case(case: Case, predictors: dict[str, Callable], inputs: tuple) -> dict:
    """Measure two warm predictions per method and evaluate all registered field gates."""
    _, _, _, z, _ = case
    s, c, fine, coarse, reserve, coords, ident = inputs
    nominals, metrics = {}, {}
    sweeps = {}
    for name, predict in predictors.items():
        if isinstance(predict, _ScaledPredictor):
            nominals[name], sweeps[name] = predict.sweep(s, c)
    for name, predict in predictors.items():
        # Warm up compilation and feature caches outside the paired timings.
        if name not in sweeps:
            predict(s, c)
    walls = {name: [] for name in predictors}
    for order in (tuple(predictors), tuple(reversed(predictors))):
        for name in order:
            start = time.perf_counter()
            x, audit = predictors[name](s, c)
            walls[name].append(time.perf_counter() - start)
            if name in nominals and not np.allclose(
                x, nominals[name][0], atol=1e-12, rtol=0
            ):
                raise ArithmeticError("Repeated inference changed the prediction")
            if name in sweeps and not math.isclose(
                audit["predicted_unabsorbed"],
                nominals[name][1]["predicted_unabsorbed"],
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise ArithmeticError("Repeated inference changed the reserve")
            nominals[name] = x, audit
    for name, predict in predictors.items():
        x, audit = nominals[name]
        d = scoring.assess(x, fine, coarse, s, c, z, 256.0, audit, reserve)
        if name not in sweeps:
            varied = [x if f == 1 else predict(f * s, c)[0] for f in FACTORS]
            sweeps[name] = {"response": scoring.response_metrics(varied)}
        metrics[name] = {
            **d,
            **sweeps[name],
            "wall_seconds": walls[name],
            "median_wall_seconds": median(walls[name]),
            "prediction_sha256": data.teacher._digest(x),
        }
    if competition.NAME in nominals and response.NAME in nominals:
        metrics[competition.NAME]["max_abs_change_vs_response"] = float(
            np.max(np.abs(nominals[competition.NAME][0] - nominals[response.NAME][0]))
        )
    return {
        "case": list(case),
        "sources": {
            **ident,
            **{
                k: data.teacher._digest(v)
                for k, v in (
                    ("source", s),
                    ("capacity", c),
                    ("reference_1536", fine),
                    ("reference_384", coarse),
                )
            },
        },
        "methods": metrics,
        "source_multipliers": FACTORS,
        "regions": paired._focus(
            coords,
            {"d1536": fine, "d384": coarse, **{n: a[0] for n, a in nominals.items()}},
        ),
    }


def _receipt(output: Path, case: Case, identity: dict | None) -> dict | None:
    path = output / "scores" / (case_id(case) + ".json")
    if not path.exists():
        return None
    result = data.read_result(path)
    if result.get("case") != list(case) or result.get("identity") != identity:
        raise ValueError(f"Score belongs to another case or model at {path}")
    return result


def _models(previous: Path, work: Path, output: Path) -> tuple[dict, dict, dict]:
    from . import island_distilled_emulator as emulator

    cfg = data.read_result(output / "campaign.json")
    if cfg.get("competition"):
        return competition.models(output, cfg)
    base = legacy.load_bundle(work / "selection.json", candidate="monotone_surrogate")
    prior = front.attach(base, previous / "front.json")
    student = emulator.load(output / "emulator.json")
    identity = {
        "front": prior["model_sha256"],
        "distilled": data.teacher._checksum(student),
    }
    if cfg.get("spatial"):
        for name in spatial.methods(output):
            m = spatial.module(name).load(output / (name + ".json"))
            if m["parent"]["sha256"] != student["sha256"]:
                raise ValueError("Spatial fit differs from parent CNN")
            if bool(m.get("continuous")) != (name == spatial.CANDIDATE):
                raise ValueError(
                    "Spatial checkpoint does not match the requested method"
                )
            identity[name] = m["sha256"]
        if cfg.get("continuous") and spatial.CANDIDATE not in identity:
            raise ValueError("Campaign requires a continuous checkpoint")
        if cfg.get("geometry"):
            control = spatial.module(spatial.CANDIDATE).load(output / "continuous.json")
            identity[geometry.NAME] = geometry.identity(output, control)
            if cfg.get("response"):
                identity[response.NAME] = response.identity(
                    output, identity[geometry.NAME], control
                )
    return student, prior, identity


def _adoption_receipt(output: Path, cfg: dict) -> dict | None:
    path = output / "adopted.json"
    if not path.is_file():
        return None
    receipt = data.read_result(path)
    if receipt["campaign_checksum"] != data.teacher._checksum(cfg):
        raise ValueError("Adopted weights belong to a different validation campaign")
    if cfg.get("geometry") and geometry.NAME not in receipt["model_identity"]:
        raise ValueError("Geometry model missing from adoption receipt")
    if cfg.get("response") and response.NAME not in receipt["model_identity"]:
        raise ValueError("Response model missing from adoption receipt")
    if cfg.get("competition") and (
        set(receipt["model_identity"]) != set(competition.METHODS)
        or "competition_report" not in receipt
        or "response_heads" not in receipt
    ):
        raise ValueError("Competition comparison missing from adoption receipt")
    return receipt


def _adopted_identity(output: Path, cfg: dict) -> dict | None:
    receipt = _adoption_receipt(output, cfg)
    return receipt["model_identity"] if receipt else None


def _adopt_validation_models(output: Path, cfg: dict) -> None:
    """Authenticate completed inputs and publish the model identities for all workers."""
    previous, work = Path(cfg["previous"]), Path(cfg["work"])
    if cfg.get("competition"):
        upstream = data.read_result(output / "reference_plan.json")
        upstream["revision"] = Path(upstream["previous"]).name
        if Path(upstream["previous"]).resolve() != previous.resolve():
            raise ValueError("Competition references differ from the pinned plan")
    else:
        upstream = json.loads((previous / "campaign.json").read_text())
    if (
        previous.name != REFERENCE
        or upstream["revision"] != REFERENCE
        or work.name != PARENT
        or any(
            Path(upstream[k]).resolve() != Path(cfg[k]).resolve()
            for k in ("study", "work", "fine", "coarse")
        )
    ):
        raise ValueError("Pinned reference campaign differs from the validation inputs")
    study = Path(cfg["study"])
    runtime = json.loads((study / "campaign.json").read_text())["parent"]
    if Path(runtime).resolve() != Path(cfg["runtime"]).resolve():
        raise ValueError("Reference campaign uses a different native runtime")
    trained = Path(cfg["trained"])
    spatial.adopt(
        output, trained, revision=cfg.get("control_revision", cfg["revision"])
    )
    if cfg.get("competition"):
        competition.fit(output, cfg)
    elif cfg.get("response"):
        response.fit(output, cfg)
    elif cfg.get("geometry"):
        geometry.fit(output, trained)
    _, prior, identity = _models(previous, work, output)
    receipt = {
        "campaign_checksum": data.teacher._checksum(cfg),
        "model_identity": identity,
    }
    if cfg.get("response"):
        receipt["response_heads"] = response.selection(output, identity[response.NAME])
    if cfg.get("competition"):
        receipt["competition_report"] = prior
    campaign._pin(output / "adopted.json", data.signed(receipt))


def _produce_training(output, task, study, threads):
    receipt, _, args = _training_jobs(output)[task]
    if receipt.exists():
        data.read_result(receipt)
    elif len(args) == 1:
        data.native_series(output, TRAIN_SEED, *args, training_epochs=TRAIN_EPOCHS)
    else:
        z, arm = args
        data.transport(
            study,
            output,
            TRAIN_SEED,
            z,
            arm,
            1536,
            threads,
            training_epochs=TRAIN_EPOCHS,
        )


def _worker(output: Path, task: str, threads: int):
    from . import island_distilled_emulator as emulator

    if task.startswith("standalone_"):
        from . import island_distilled_gadi_train as standalone

        return standalone.worker(output, task, threads)
    if task == "predict":
        from .island_forecast_pbs import worker

        return worker(output)
    if task == "reference_manifest":
        from .island_reference_pbs import prepare_front

        return prepare_front(output)
    cfg, (study, work, previous, fine, coarse) = _config(output)
    with campaign._lock(output / "locks", task):
        if task == "adopt":
            return _adopt_validation_models(output, cfg)
        if task == "exposure":
            from . import island_exposure_gadi

            return island_exposure_gadi.run(
                output, cfg, threads, _adopted_identity(output, cfg)
            )
        if cfg["multi_epoch"] and task.startswith("training_"):
            return _produce_training(output, task, study, threads)
        if task == "fit":
            if not (output / "emulator.json").exists():
                fit(study, work, output, extra=output if cfg["multi_epoch"] else None)
            emulator.load(output / "emulator.json")
            return
        adopted = _adopted_identity(output, cfg)
        if task == "report" and adopted is not None:
            result = report(output, adopted, write=False)
            if not result["complete"]:
                raise RuntimeError(
                    "PBS score jobs finished with missing validation cases"
                )
            _save(output / "summary.json", data.signed(result))
            return result
        student, prior, identity = _models(previous, work, output)
        if adopted is not None and identity != adopted:
            raise ValueError("Validation weights changed after adoption")
        if task == "report":
            return report(output, identity, write=True)
        subset = [
            c for c in cases(cfg["multi_epoch"]) if task in (case_id(c), task_id(c))
        ]
        if not subset:
            raise ValueError(f"Unknown evaluation task {task}")
        dest = output / "scores"
        dest.mkdir(parents=True, exist_ok=True)
        for case in subset:
            if _receipt(output, case, identity):
                continue
            _, _, _, z, periods = case
            geo = {"redshift": z, "box_len": 256.0, "periods": periods}
            predictions = (
                {}
                if cfg.get("competition")
                else {
                    "front": partial(legacy.forecast, prior, threads=threads, **geo),
                    "distilled": partial(emulator.predict, student, **geo),
                }
            )
            inputs = inputs_for(case, study, work, fine, coarse)
            reuse = cfg.get("competition") and prior["reuse_response"]
            if cfg.get("spatial"):
                required = identity.copy()
                if reuse:
                    del required[competition.NAME]
                predictions.update(
                    _spatial_predictors(output, required, geo, case, inputs[-1])
                )
            row = score_case(case, predictions, inputs)
            if reuse:
                competition.reuse_score(row)
            _save(
                dest / (case_id(case) + ".json"),
                data.signed({**row, "identity": identity}),
            )


def _spatial_predictors(output, identity, geo, case, sources):
    """Load precisely the spatial weights recorded by this score worker."""
    predictors = {}
    ordered = (spatial.CANDIDATE, *competition.METHODS)
    for name in (*spatial.MODELS, *ordered):
        if name not in identity:
            continue
        api = spatial.module(spatial.CANDIDATE if name in ordered else name)
        model = api.load(output / (name + ".json"))
        if identity[name] != model["sha256"]:
            raise ValueError("Spatial checkpoint changed during evaluation")
        predict = partial(api.predict, model, **geo)
        if name in ordered:
            if case[0] != "historical":
                _check_held_out(model, sources.get("initial_density_sha256"))
            sweep = partial(api.predict_scales, model, **geo)
            if name == competition.NAME:
                predict = partial(competition.predict, predict)
                sweep = partial(competition.predict_scales, sweep)
            predict = _ScaledPredictor(predict, sweep)
        predictors[name] = predict
    return predictors


def _check_held_out(model, ic):
    """Reject a held-out initial density used to fit or calibrate the candidate."""
    fitted = {r["ic"] for r in model["parent"]["training"]["cases"]}
    calibrated = set(model["spectral_initial_conditions"])
    if not ic or not fitted or not calibrated or ic in fitted | calibrated:
        raise ValueError("Missing or overlapping held-out initial conditions")


def _joint_power_bound(score):
    """Bound the larger fractional error attainable at the predicted neutral mass."""
    power = score["power"]
    b, t = score["mass_xhi"], score["reference_mass_xhi"]
    if (
        min(b, t) <= 0
        or power["reference_within_one_ulp_of_ionized"]
        or power["prediction_within_one_ulp_of_ionized"]
        or not any(q["primary"] and q["reference_power"] > 0 for q in power["bins"])
    ):
        return None
    # The normalized ratio equals the raw ratio times (t / b)^2. Equal and
    # opposite signed errors minimize their maximum at fixed neutral mass.
    scale = max(b, t)
    x, y = (b / scale) ** 2, (t / scale) ** 2
    bound = abs(x - y) / (x + y)
    return {
        "neutral_mass_ratio": b / t,
        "optimal_raw_power_ratio": 2 * x / (x + y),
        "min_joint_fractional_error": bound,
        "mass_compatible_with_power_tol": bound <= scoring.POWER_TOL,
    }


def _primary_spectra(scores: list[dict]) -> dict:
    """Separate measurable 5% tests from matched zero shells and ionized endpoints."""
    size = data.GEOMETRY["dimension"]
    width = 2 * math.pi / data.GEOMETRY["box_len"]
    expected = [(i, 4 * i + 2 <= size) for i in range(1, size // 2 + 1)]
    measured = passed = floor = zero = missing = undefined = 0
    raw, normalized = [], []
    valid = True
    for score in scores:
        power = score["power"]
        shells = power["bins"]
        actual = [(math.floor(q["k"] / width + 0.5), q["primary"]) for q in shells]
        if actual != expected or any(q["modes"] <= 0 for q in shells):
            missing += 1
            valid = False
            continue
        if power["reference_within_one_ulp_of_ionized"]:
            floor += 1
            valid &= power["prediction_within_one_ulp_of_ionized"]
            continue
        ok = True
        observable = False
        for q in shells:
            if not q["primary"]:
                continue
            if q["reference_power"] == 0:
                ok &= q["prediction_power"] == 0
                continue
            observable = True
            a, b = q["signed_raw"], q["signed_normalized"]
            if not all(v is not None and math.isfinite(v) for v in (a, b)):
                undefined += 1
                ok = False
                continue
            raw.append(abs(a))
            normalized.append(abs(b))
            ok &= max(abs(a), abs(b)) <= scoring.POWER_TOL
        if observable:
            measured += 1
            passed += int(ok)
        else:
            zero += 1
        valid &= ok
    return {
        "tolerance": scoring.POWER_TOL,
        "primary_shells_per_field": sum(primary for _, primary in expected),
        "measurable_fields": measured,
        "measurable_passed": passed,
        "ionized_endpoint_fields": floor,
        "zero_primary_power_fields": zero,
        "incomplete_shell_fields": missing,
        "undefined_positive_reference_shells": undefined,
        "worst_raw_error": max(raw, default=None),
        "worst_normalized_error": max(normalized, default=None),
        "pass": bool(valid and measured),
    }


def _coverage(rows, contrasts, histories, selected):
    """Check the full registered design, distinct initial conditions and path controls."""
    registered = list(cases(True))
    counts = {}
    for cohort in dict.fromkeys(case[0] for case in registered):
        counts[cohort] = {
            "completed": sum(case[0] == cohort for case, _ in rows),
            "expected": sum(case[0] == cohort for case in registered),
        }
    ic, controls = {}, {}
    for (group, seed, arm, _z, _p), row in rows:
        src = row["sources"]
        if group == "historical":
            controls.setdefault(arm, set()).add((src["source"], src["capacity"]))
        else:
            ic.setdefault(seed, set()).add(src.get("initial_density_sha256"))
    seeds = {c[1] for c in registered if c[0] != "historical"}
    unique = {s: next(iter(v)) for s, v in ic.items() if len(v) == 1 and all(v)}
    steps = sum(len(h[selected]["steps"]) for h in histories.values())
    expected_steps = len(data.HISTORY_SEEDS) * (len(data.EPOCHS) - 1) * len(data.ARMS)
    return {
        "cohorts": counts,
        "slope_pairs": len(contrasts),
        "expected_slope_pairs": len(registered) // len(data.ARMS),
        "adjacent_steps": steps,
        "expected_adjacent_steps": expected_steps,
        "missing_or_mixed_initial_conditions": sorted(seeds - unique.keys()),
        "distinct_initial_conditions": len(set(unique.values())),
        "expected_initial_conditions": len(seeds),
        "same_path_inputs": controls.keys() == set(data.ARMS)
        and all(len(v) == 1 for v in controls.values()),
        "complete_source_sweep": bool(rows)
        and all(tuple(r["source_multipliers"]) == FACTORS for _, r in rows),
    }


def _report_methods(output, cfg, identity):
    """Select each campaign's preregistered model before opening scores."""
    if cfg.get("competition"):
        if identity and set(identity) != set(competition.METHODS):
            raise ValueError("Incomplete competition comparison")
        return competition.METHODS, competition.NAME
    if not cfg.get("spatial"):
        return METHODS, "distilled"
    if cfg.get("geometry"):
        methods = (*METHODS, *spatial.MODELS, spatial.CANDIDATE, geometry.NAME)
        if cfg.get("response"):
            methods += (response.NAME,)
        if identity and set(methods) != set(identity):
            raise ValueError(f"Incomplete {methods[-1]} comparison")
        return methods, methods[-1]
    if not identity:
        return (*METHODS, *spatial.methods(output)), spatial.selected(output)
    candidates = (*spatial.MODELS, spatial.CANDIDATE)
    methods = (*METHODS, *(n for n in candidates if n in identity))
    if cfg.get("continuous") and spatial.CANDIDATE not in identity:
        raise ValueError("Campaign requires a continuous checkpoint")
    if spatial.PRIMARY not in methods or set(methods) != set(identity):
        raise ValueError("Incompatible spatial model identity")
    return (
        methods,
        spatial.CANDIDATE if spatial.CANDIDATE in identity else spatial.PRIMARY,
    )


def _method_summary(ds, n, contrasts):
    """Score a single method over either a cohort or the full campaign."""
    return {
        "fields": len(ds),
        **{
            "median_" + kind: median(d[kind] for d in ds)
            for kind in (
                "cold_wall_seconds",
                "sweep_wall_seconds",
                "amortized_wall_seconds",
            )
            if all(kind in d for d in ds)
        },
        "mean_mae": float(np.mean([d["mae"] for d in ds])),
        "mean_rmse": float(np.mean([d["rmse"] for d in ds])),
        "all_shells_power_passed": sum(d["power"]["pass"] for d in ds),
        "primary_power_passed": sum(d["power"]["primary_pass"] for d in ds),
        "primary_spectra": _primary_spectra(ds),
        **{
            key + "_passed": sum(d["gates"][key] for d in ds)
            for key in (
                "global_mean",
                "grid",
                "objects",
                "reserve",
                "ledger",
                "endpoint",
            )
        },
        **{
            key + "_passed": sum(d["response"][key] for d in ds)
            for key in ("monotone", "contracting")
        },
        "source_response_passed": sum(d["response"]["pass"] for d in ds),
        "worst_reserve_error_per_H": max(abs(d["reserve_error_per_H"]) for d in ds),
        "slope_pairs": len(contrasts),
        **{
            quantity + "_slope_passed": sum(
                c["models"][n][quantity]["pass"] for c in contrasts
            )
            for quantity in ("volume", "mass")
        },
        "stable_islands_found": sum(
            d["islands"]["stable_teacher_islands_recovered"] for d in ds
        ),
        "stable_islands": sum(d["islands"]["stable_teacher_islands"] for d in ds),
        "false_islands": sum(d["islands"]["false_islands"] for d in ds),
        "worst_raw_power_error": max(
            (d["power"]["raw_max"] for d in ds if d["power"]["raw_max"] is not None),
            default=None,
        ),
        "worst_normalized_power_error": max(
            (
                d["power"]["normalized_max"]
                for d in ds
                if d["power"]["normalized_max"] is not None
            ),
            default=None,
        ),
        "max_ledger_residual": max(d["relative_photon_residual"] for d in ds),
    }


def report(output: Path, identity: dict | None, *, write: bool) -> dict:
    """Aggregate all fields, paired slope contrasts, and adjacent-redshift changes."""
    missing, rows, pairs = [], [], {}
    cfg = data.read_result(output / "campaign.json")
    methods, selected = _report_methods(output, cfg, identity)
    metrics = {n: [] for n in methods}
    failed = {n: [] for n in methods}
    full = cfg["multi_epoch"]
    for case in cases(full):
        cohort, seed, arm, z, p = case
        row = _receipt(output, case, identity) if identity else None
        if not row:
            missing.append(case_id(case))
            continue
        if row["methods"].keys() != set(methods):
            raise ValueError(f"Score has the wrong methods for {case_id(case)}")
        rows.append((case, row))
        pairs.setdefault((cohort, seed, z, p), {})[arm] = row["methods"]
        for name in methods:
            d = row["methods"][name]
            gates = {**d["gates"], "source_response": d["response"]["pass"]}
            metrics[name].append(d)
            if not all(gates.values()):
                failed[name].append(
                    {
                        "case": case_id(case),
                        "failed": [k for k, v in gates.items() if not v],
                    }
                )
    contrasts = []
    for (cohort, seed, z, p), pair in pairs.items():
        if len(pair) != len(data.ARMS):
            continue
        comparisons = {}
        for n in methods:
            c = _contrast(pair["rising"][n], pair["falling"][n])
            for quantity in ("volume", "mass"):
                c[quantity]["rising_minus_falling_pp"] = c[quantity].pop(
                    "dense_minus_diffuse_pp"
                )
            comparisons[n] = c
            if not c["pass"]:
                failed[n].append(
                    {
                        "seed": seed,
                        "z": z,
                        "cohort": cohort,
                        "periods": p,
                        "failed": ["slope"],
                    }
                )
        contrasts.append(
            {
                "cohort": cohort,
                "seed": seed,
                "z": z,
                "periods": p,
                "models": comparisons,
            }
        )
    summary = {n: _method_summary(ds, n, contrasts) for n, ds in metrics.items() if ds}
    reference, baseline = competition.METHODS[:2] if cfg.get("competition") else METHODS
    ratios = [
        r["methods"][baseline]["median_wall_seconds"]
        / r["methods"][reference]["median_wall_seconds"]
        for _, r in rows
    ]
    elapsed = median(ratios) if ratios else None
    relative = (
        {
            n: median(
                [
                    r["methods"][n]["median_wall_seconds"]
                    / r["methods"][baseline]["median_wall_seconds"]
                    for _, r in rows
                ]
            )
            for n in methods
            if all("median_wall_seconds" in r["methods"][n] for _, r in rows)
        }
        if rows
        else {}
    )
    histories = {
        str(seed): {
            n: history.changes(
                [
                    (z, arm, row["methods"][n])
                    for (group, sid, arm, z, _p), row in rows
                    if group == "history" and sid == seed
                ],
                data.EPOCHS,
                data.ARMS,
            )
            for n in methods
        }
        for seed in (data.HISTORY_SEEDS if full else ())
    }
    coverage = _coverage(rows, contrasts, histories, selected)
    scoped_pass = bool(rows) and not missing and not failed[selected]
    release = {
        "full_scope": full,
        "all_scientific_gates": scoped_pass,
        "all_cohorts": all(
            v["completed"] == v["expected"] for v in coverage["cohorts"].values()
        ),
        "all_slope_pairs": coverage["slope_pairs"] == coverage["expected_slope_pairs"],
        "all_adjacent_steps": coverage["adjacent_steps"]
        == coverage["expected_adjacent_steps"],
        "initial_conditions": coverage["distinct_initial_conditions"]
        == coverage["expected_initial_conditions"]
        and not coverage["missing_or_mixed_initial_conditions"],
        "same_path_inputs": coverage["same_path_inputs"],
        "complete_source_sweep": coverage["complete_source_sweep"],
        "primary_spectra": bool(rows) and summary[selected]["primary_spectra"]["pass"],
    }
    result = {
        "schema": "paired-competition-L256-v1"
        if cfg.get("competition")
        else "paired-distilled-L256-v1",
        "scope": "full" if full else "late-only",
        "output": str(output),
        "model_identity": identity,
        "selected": selected,
        "selected_checkpoint": str(
            output / ((selected if selected != "distilled" else "emulator") + ".json")
        ),
        "complete": not missing,
        "completed": len(rows),
        "expected": len(rows) + len(missing),
        "missing": missing,
        "summary": summary,
        "failed_gates": failed,
        "slopes": contrasts,
        "joint_power_bounds": {
            case_id(case): {
                name: _joint_power_bound(row["methods"][name]) for name in methods
            }
            for case, row in rows
        },
        "adjacent_redshift_steps": histories,
        f"median_{baseline}_over_{reference}_wall": elapsed,
        f"median_over_{baseline}_wall": relative,
        "all_scientific_gates_pass": scoped_pass,
        "validation_coverage": coverage,
        "full_release_checks": release,
        "full_release_passed": all(release.values()),
        f"at_least_as_fast_as_{reference}": (
            median(
                r["methods"][selected]["median_wall_seconds"]
                / r["methods"][reference]["median_wall_seconds"]
                for _, r in rows
            )
            <= 1
            if selected in relative
            else None
        ),
    }
    if cfg.get("geometry") and not cfg.get("competition"):
        result["geometry_vs_continuous"] = geometry.paired(rows)
    if cfg.get("response"):
        result["response_vs_geometry"] = geometry.paired(
            rows, baseline=geometry.NAME, trial=response.NAME
        )
        result["response_minus_geometry_by_cohort"] = response.by_cohort(
            rows, contrasts, _method_summary
        )
        if adopted := _adoption_receipt(output, cfg):
            if adopted["model_identity"] != identity:
                raise ValueError("Response selection belongs to a different campaign")
            result["response_heads"] = adopted["response_heads"]
        if cfg.get("competition"):
            if not adopted:
                raise ValueError("Missing competition adoption receipt")
            competition.comparison(
                result, rows, contrasts, _method_summary, adopted["competition_report"]
            )
    if write:
        _save(output / "summary.json", data.signed(result))
    sys.stdout.write(
        f"Scored {len(rows)}/{result['expected']}. Model {result['selected_checkpoint']}. Report {output / 'summary.json'}.\n"
    )
    return result


def _live_legacy_scores(
    output: Path, pending: list[Case], field_jobs: dict[Case, list[str]]
) -> dict[str, str]:
    """Reconnect already-queued older groups and singles before scheduling missing fields."""
    file = output / "successor_jobs.json"
    if not file.is_file():
        return {}
    deps = {}
    for case in pending:
        deps.setdefault(task_id(case), set()).update(field_jobs.get(case, ()))
    live = {}
    with campaign._lock(output, "successor_jobs"):
        jobs = json.loads(file.read_text())
        for key in sorted(deps.keys() & jobs.keys()):
            attempt = jobs[key][-1]
            # Per-field jobs submitted by this driver have recorded dependencies.
            if "dependencies" not in attempt:
                job = campaign.current_job(attempt)
                if job and campaign._covers_dependencies(job, attempt, deps[key]):
                    live[key] = job
                    attempt["verified_dependencies"] = sorted(deps[key])
        _save(file, jobs)
    return live


# Keep qsub -W depend requests short even when all 206 fields are pending.
REPORT_FANIN = 24


def _report_dependencies(output, registered, scores, prepare, launch):
    """Reuse a covering flat report, or submit a bounded tree of PBS afterok joins."""
    direct = list(dict.fromkeys([*prepare, *scores.values()]))
    registry = output / "successor_jobs.json"
    previous_joins = False
    if registry.is_file():
        with campaign._lock(output, "successor_jobs"):
            jobs = campaign._read(registry)
            previous_joins = any(task.startswith("report_join_") for task in jobs)
            attempts = jobs.get("report", [])
            if attempts:
                previous = attempts[-1]
                # An earlier flat qsub might have reached PBS before its ID was saved.
                # Recover by name only if the recorded direct parents could cover this run.
                if "dependencies" not in previous or set(direct) <= set(
                    previous["dependencies"]
                ):
                    live = campaign.current_job(previous)
                    covers = live and campaign._covers_dependencies(
                        live, previous, direct
                    )
                    if covers and "dependencies" not in previous:
                        previous["verified_dependencies"] = sorted(direct)
                    _save(registry, jobs)
                    if covers:
                        return live
    if len(direct) <= REPORT_FANIN and not previous_joins:
        return launch("report", direct, metadata=True)

    # Fixed case positions keep a partially completed group's identity on resubmission.
    # An afterok only needs still-pending parents; completed fields have signed receipts.
    layer = [scores.get(case) for case in registered]
    level = 0
    while len(layer) + len(prepare) > REPORT_FANIN:
        next_layer = []
        for group, start in enumerate(range(0, len(layer), REPORT_FANIN)):
            parents = list(
                dict.fromkeys(p for p in layer[start : start + REPORT_FANIN] if p)
            )
            join = (
                launch(f"report_join_{level}_{group}", parents, metadata=True)
                if parents
                else None
            )
            next_layer.append(join)
        layer = next_layer
        level += 1
    return launch(
        "report",
        list(dict.fromkeys([*prepare, *(j for j in layer if j)])),
        metadata=True,
    )


def _validation_resources(cfg, task, metadata):
    metadata_resources = "ncpus=1,mem=8GB,jobfs=1GB,walltime=01:00:00"

    options = {"resources": metadata_resources} if metadata else {}
    if task == "exposure":
        options["resources"] = "ncpus=32,mem=128GB,jobfs=8GB,walltime=24:00:00"
    elif task == "adopt" and cfg.get("geometry"):
        memory = 64 if cfg.get("response") else 40
        options["resources"] = f"ncpus=8,mem={memory}GB,jobfs=8GB,walltime=24:00:00"
    elif cfg.get("response") and not metadata:
        options["resources"] = "ncpus=8,mem=48GB,jobfs=8GB,walltime=24:00:00"
    if task.startswith("report_join_"):
        options["resources"] = "ncpus=1,mem=1GB,jobfs=1GB,walltime=00:05:00"
    return options


def schedule_after_training(
    output: Path,
    cfg: dict,
    train_jobs: list[str],
    reference_jobs: list[str],
    *,
    worker_revision: str | None = None,
    field_jobs: dict[Case, list[str]] | None = None,
) -> str | None:
    """Queue spatial validation behind pending PBS jobs without opening fields or weights."""
    if cfg.get("competition") and not cfg.get("response"):
        raise ValueError("Competition requires its paired response control")
    if cfg.get("response") and not cfg.get("geometry"):
        raise ValueError("Response requires its paired geometry control")
    if cfg.get("geometry") and (
        recovery.CURRENT.get() is None
        or not cfg.get("continuous")
        or not cfg.get("multi_epoch")
    ):
        raise ValueError("Geometry requires the full paired PBS controller")
    if not cfg.get("spatial") or not cfg.get("trained"):
        raise ValueError("Spatial validation requires its standalone training campaign")
    output = output.resolve()
    repo = Path(__file__).resolve().parents[3]
    worker_revision = worker_revision or cfg["revision"]

    def launch(task, deps, *, metadata=False):
        env = {
            "PC_DISTILLED_TASK": task,
            "PC_DISTILLED_OUTPUT": str(output),
            "PC_DISTILLED_REVISION": worker_revision,
            "PC_DISTILLED_RUNTIME": cfg["runtime"],
        }
        options = _validation_resources(cfg, task, metadata)
        return campaign._launch(
            repo,
            worker_revision,
            output,
            task,
            WORKER,
            env,
            deps,
            check_dependencies=True,
            **options,
        )

    with campaign._lock(output, "submit"):
        campaign._pin(output / "campaign.json", data.signed(cfg))
        registered = list(cases(cfg["multi_epoch"]))
        # Signed score contents and model identities are verified by the report worker.
        # On resubmission, checking their atomic paths here avoids loading full coevals.
        pending = [
            c
            for c in registered
            if not (output / "scores" / (case_id(c) + ".json")).is_file()
        ]
        upstream = list(dict.fromkeys([*train_jobs, *reference_jobs]))
        receipt = _adoption_receipt(output, cfg)
        adopted = receipt["model_identity"] if receipt is not None else None
        if cfg.get("graph_search") and receipt is not None:
            choice = receipt["competition_report"]
            if cfg.get("exposure_audit"):
                from . import island_exposure_gadi

                if not island_exposure_gadi.ready(output, adopted):
                    return launch("exposure", [])
            if type(choice.get("selected")) is not bool:
                raise ValueError("Missing graph search decision")
            if not choice["selected"]:
                if upstream or len(pending) != len(registered):
                    raise ValueError("Unexpected tasks or scores for a rejected graph")
                decision = competition.rejection(output, receipt, len(registered))
                campaign._pin(output / "summary.json", data.signed(decision))
                return None
        ready = (
            spatial.ready(output, True)
            and (not cfg.get("geometry") or (output / "geometry.json").is_file())
            and (not cfg.get("response") or (output / "response.json").is_file())
            and (not cfg.get("competition") or (output / "competition.json").is_file())
        )
        summary = output / "summary.json"
        if not upstream and adopted is not None and ready and summary.is_file():
            record = data.read_result(summary)
            if (
                record["complete"]
                and record["output"] == str(output)
                and record["model_identity"] == adopted
                and (not cfg["multi_epoch"] or "full_release_passed" in record)
                and record["expected"] == record["completed"] == len(registered)
                and not record["missing"]
                and not pending
            ):
                return None

        prepare = []
        if upstream or adopted is None or not ready:
            prepare.append(launch("adopt", upstream, metadata=not cfg.get("geometry")))
        wave = recovery.CURRENT.get()
        if wave and (prepare or any((field_jobs or {}).values())):
            return recovery.PENDING
        legacy = {} if wave else _live_legacy_scores(output, pending, field_jobs or {})
        scores = {}
        for case in pending:
            if task_id(case) in legacy:
                scores[case] = legacy[task_id(case)]
            else:
                inputs = (field_jobs or {}).get(case, ())
                scores[case] = launch(
                    case_id(case), list(dict.fromkeys([*prepare, *inputs]))
                )
        if wave:
            return recovery.PENDING if scores else launch("report", [], metadata=True)
        return _report_dependencies(output, registered, scores, prepare, launch)


def schedule(output: Path, cfg: dict) -> None:
    """Deduplicate PBS submissions and make evaluation depend on the frozen checkpoint."""
    repo = Path(__file__).resolve().parents[3]
    with campaign._lock(output, "submit"):
        campaign._pin(output / "campaign.json", data.signed(cfg))
        for key in (
            ("study", "work", "previous", "fine", "coarse")
            if cfg["multi_epoch"]
            else ("study", "work", "previous")
        ):
            if not Path(cfg[key]).is_dir():
                raise FileNotFoundError(
                    f"Missing {key} archive at {cfg[key]}; use the run action to complete the reference campaign"
                )

        def launch(task, deps=()):
            env = {
                "PC_DISTILLED_TASK": task,
                "PC_DISTILLED_OUTPUT": str(output),
                "PC_DISTILLED_REVISION": cfg["revision"],
                "PC_DISTILLED_RUNTIME": cfg["runtime"],
            }
            return campaign._launch(
                repo, cfg["revision"], output, task, WORKER, env, deps
            )

        identity = None
        if cfg.get("spatial"):
            spatial.adopt(output, Path(cfg["trained"]), revision=cfg["revision"])
        if spatial.ready(output, cfg.get("spatial", False)):
            _, _, identity = _models(Path(cfg["previous"]), Path(cfg["work"]), output)
        training_ids = {}
        if cfg["multi_epoch"] and not identity:
            for task, (path, deps, _) in _training_jobs(output).items():
                if not path.exists():
                    training_ids[task] = launch(
                        task, [training_ids.get(d) for d in deps]
                    )
        fit_job = None if identity else launch("fit", list(training_ids.values()))
        todo = sorted(
            {
                task_id(c)
                for c in cases(cfg["multi_epoch"])
                if not _receipt(output, c, identity)
            }
        )
        deps = [launch(t, [fit_job]) for t in todo]
        if deps:
            launch("report", deps)
        else:
            report(output, identity, write=True)


def watch(output: Path) -> dict:
    """Wait for independent field results, reporting failed PBS jobs and logs."""
    last = None
    while True:
        cfg, (_, work, previous, _, _) = _config(output)
        have_model = spatial.ready(output, cfg.get("spatial", False))
        if have_model:
            _, _, identity = _models(previous, work, output)
            undone = {
                task_id(c)
                for c in cases(cfg["multi_epoch"])
                if not _receipt(output, c, identity)
            }
        else:
            undone = {"fit"}
            if cfg["multi_epoch"]:
                undone.update(
                    task
                    for task, (path, _, _) in _training_jobs(output).items()
                    if not path.exists()
                )
        if not undone:
            return report(output, identity, write=True)
        if len(undone) != last:
            sys.stdout.write(f"{len(undone)} pending task groups in {output}\n")
            sys.stdout.flush()
            last = len(undone)
        failed = campaign._terminal(
            [(output / "successor_jobs.json", t) for t in sorted(undone)]
        )
        if failed:
            # A worker may have atomically published its final output between the scan and qstat.
            task = failed[0][1]
            if (
                task.startswith("training_")
                and _training_jobs(output)[task][0].is_file()
            ):
                continue
            if task == "fit" and spatial.ready(output, cfg.get("spatial", False)):
                continue
            if have_model and all(
                _receipt(output, c, identity)
                for c in cases(cfg["multi_epoch"])
                if task_id(c) == task
            ):
                continue
            raise SystemExit(failed[1])
        time.sleep(60)


def main() -> None:
    """Run the PBS submission, worker, monitoring or report command."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("submit", "worker", "watch", "status"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--revision")
    cli.add_argument("--late-only", action="store_true")
    cli.add_argument("--spatial", action="store_true")
    cli.add_argument("--trained", type=Path)
    cli.add_argument("--task")
    cli.add_argument("--threads", type=int, default=1)
    args = cli.parse_args()
    output = args.output.resolve()
    if args.action == "worker":
        _worker(output, args.task, args.threads)
    elif args.action == "submit":
        previous = args.previous.resolve()
        upstream = json.loads((previous / "campaign.json").read_text())
        if (
            previous.name != REFERENCE
            or upstream["revision"] != REFERENCE
            or Path(upstream["work"]).name != PARENT
        ):
            raise ValueError("Wrong reference revision or training split")
        cfg = {k: upstream[k] for k in ("study", "work", "fine", "coarse")}
        cfg.update(
            multi_epoch=not args.late_only,
            previous=str(previous),
            revision=args.revision,
            runtime=json.loads((Path(cfg["study"]) / "campaign.json").read_text())[
                "parent"
            ],
        )
        if args.spatial:
            cfg["spatial"] = True
            if args.trained is None:
                cli.error(
                    "--spatial requires the registered standalone --trained directory"
                )
            cfg["trained"] = str(args.trained.resolve())
        schedule(output, cfg)
    elif args.action == "watch":
        watch(output)
    elif (output / "campaign.json").is_file() and spatial.ready(
        output, data.read_result(output / "campaign.json").get("spatial", False)
    ):
        _, (_, work, previous, _, _) = _config(output)
        report(output, _models(previous, work, output)[2], write=False)
    else:
        sys.stdout.write(
            f"Awaiting fitted emulator at {output / 'emulator.json'}. Report {output / 'summary.json'}.\n"
        )


if __name__ == "__main__":
    main()
