"""Compare a frozen native-input emulator with independent finite-pulse teacher fields.

Prespecified panels contain 16³ late coevals and paired 8³ source placements.
The endpoint panel probes residual neutral hydrogen near one photon per atom.
Reference transport, forecast generation and scoring are separate CLI actions.
Freeze the predictions before inspecting either reference field.
"""

import argparse
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
from time import perf_counter
from types import ModuleType

import numpy as np

from research.pc_transfer_emulator.validated.run import archive, write

from . import final_teacher_check as teacher
from . import island_distilled_emulator as emulator
from . import island_multifidelity_data as data
from . import island_scale_diagnostics as scale_diagnostics
from . import island_v3_epochs as epochs
from . import island_v3_study as study
from .island_path_forecast_score import _contrast

CASES = {
    **{f"{seed}_N16_z6.5": (seed, "N16", 6.5) for seed in (92073527, 92073557)},
    **{
        f"94789061_{arm}_z{z:g}": (94789061, arm, z)
        for z in (6.5, 7.0, 5.0)
        for arm in epochs.ARMS
    },
}
STRUCTURE_CASES = {
    **{
        f"{seed}_N16_z6.5_E0.87": (seed, "N16", 6.5, 0.87)
        for seed in (118714009, 118714057)
    },
    **{
        f"{seed}_{arm}_z{z:g}_E{eta:.2f}": (seed, arm, z, eta)
        for seed, z, eta in (
            (118714093, 6.5, 0.83),
            (118714127, 6.5, 0.90),
            (118714169, 5.0, 1.12),
        )
        for arm in epochs.ARMS
    },
}
ENDPOINT_CASES = {
    f"118744019_{arm}_z6.5_E{eta:.3f}": (118744019, arm, 6.5, eta)
    for eta in (1.005, 1.04)
    for arm in epochs.ARMS
}
BLIND_CASES = {
    f"{seed}_{arm}_z6.5_E{eta:.2f}": (seed, arm, 6.5, eta)
    for seed, eta in ((118901003, 0.86), (118901029, 0.94), (118901047, 1.02))
    for arm in epochs.ARMS
}
EPOCH_CASES = {
    f"118902023_{arm}_z{z:g}_E{eta:.2f}": (118902023, arm, z, eta)
    for z, eta in ((12.0, 0.18), (9.0, 0.45), (7.0, 0.72))
    for arm in epochs.ARMS
}
CONFIRMATION_CASES = {
    f"{seed}_{arm}_z{z:g}_E{eta:.3f}": (seed, arm, z, eta)
    for seed, z, eta in (
        (118903073, 6.5, 1.016),
        (118903033, 6.5, 0.89),
        (118903117, 8.0, 0.58),
    )
    for arm in epochs.ARMS
}
PROSPECTIVE_CASES = {
    f"{seed}_{arm}_z{z:g}_E{e:.3f}": (seed, arm, z, e)
    for seed, z, e in (
        (119807011, 6.5, 0.85),
        (119807029, 6.5, 0.93),
        (119807043, 6.5, 1.005),
        (119807057, 6.5, 1.017),
        (119807069, 6.5, 1.022),
        (119807081, 8.0, 0.55),
    )
    for arm in epochs.ARMS
} | {
    f"{seed}_N16_z6.5_E0.870": (seed, "N16", 6.5, 0.87)
    for seed in (119807097, 119807109)
}
HISTORY_CASES = {
    f"{seed}_{arm}_z{z:g}_E{e:.3f}": (seed, arm, z, e)
    for seed in (119808019, 119808043)
    for arm in epochs.ARMS
    for z, e in epochs.EPOCHS
}
RESPONSE_CASES = {
    f"{seed}_{arm}_z{z:g}_E{e:.3f}": (seed, arm, z, e)
    for seed, z, e in (
        (120907011, 6.5, 0.84),
        (120907027, 6.5, 0.90),
        (120907043, 6.5, 0.95),
        (120907059, 6.5, 0.99),
        (120907075, 6.5, 1.005),
        (120907091, 6.5, 1.015),
        (120907107, 6.5, 1.021),
        (120907123, 7.0, 0.72),
        (120907139, 8.0, 0.55),
        (120907155, 9.0, 0.45),
    )
    for arm in epochs.ARMS
} | {
    f"{seed}_N16_z6.5_E0.870": (seed, "N16", 6.5, 0.87)
    for seed in (120907171, 120907187)
}
CONFIRMATION_V4_CASES = {
    f"{seed}_{arm}_z{z:g}_E{e:.3f}": (seed, arm, z, e)
    for seed, z, e in (
        (121907011, 6.5, 0.86),
        (121907027, 6.5, 0.92),
        (121907043, 6.5, 0.96),
        (121907059, 6.5, 1.011),
        (121907075, 8.0, 0.55),
        (121907091, 7.0, 0.72),
    )
    for arm in epochs.ARMS
}
POWER_V5_CASES = {
    f"{seed}_{arm}_z{z:g}_E{e:.3f}": (seed, arm, z, e)
    for seed, z, e in (
        (122907011, 6.5, 0.84),
        (122907027, 6.5, 0.87),
        (122907043, 6.5, 0.90),
        (122907059, 6.5, 0.94),
        (122907075, 6.5, 0.97),
        (122907091, 6.5, 0.99),
        (122907107, 6.5, 1.005),
        (122907123, 6.5, 1.012),
        (122907139, 6.5, 1.020),
        (122907155, 7.0, 0.72),
    )
    for arm in epochs.ARMS
}
_SPECTRUM_V6_STAGES = [
    (6.5, e)
    for e in (
        0.83,
        0.85,
        0.87,
        0.89,
        0.91,
        0.93,
        0.95,
        0.96,
        0.98,
        0.99,
        1.001,
        1.005,
        1.01,
        1.015,
        1.02,
    )
] + [(7.0, 0.72), (7.0, 0.73), (8.0, 0.55), (8.0, 0.58), (9.0, 0.45)]
SPECTRUM_V6_CASES = {
    f"{123907011 + 16 * i}_{arm}_z{z:g}_E{e:.3f}": (123907011 + 16 * i, arm, z, e)
    for i, (z, e) in enumerate(_SPECTRUM_V6_STAGES)
    for arm in epochs.ARMS
} | {
    f"{seed}_N16_z6.5_E0.870": (seed, "N16", 6.5, 0.87)
    for seed in (123907331, 123907347)
}
TRANSFER_V6_CASES = {
    f"{124907011 + 16 * i}_{arm}_z{z:g}_E{e:.3f}": (124907011 + 16 * i, arm, z, e)
    for i, (z, e) in enumerate(
        [(6.4, 0.99), (6.4, 1.005), (6.6, 0.91), (6.6, 0.97), (7.5, 0.67), (10.0, 0.32)]
    )
    for arm in epochs.ARMS
}
_FINAL_V7_STAGES = [
    (6.5, e)
    for e in (
        0.81,
        0.83,
        0.85,
        0.87,
        0.89,
        0.91,
        0.93,
        0.95,
        0.96,
        0.97,
        0.98,
        0.99,
        1.001,
        1.005,
        1.010,
        1.012,
        1.015,
        1.018,
        1.020,
    )
] + [
    (7.0, 0.72),
    (7.0, 0.73),
    (8.0, 0.55),
    (8.0, 0.58),
    (9.0, 0.45),
    (6.4, 0.99),
    (6.6, 0.97),
]
FINAL_V7_CASES = {
    f"{125907011 + 16 * i}_{arm}_z{z:g}_E{e:.3f}": (125907011 + 16 * i, arm, z, e)
    for i, (z, e) in enumerate(_FINAL_V7_STAGES)
    for arm in epochs.ARMS
} | {
    f"{seed}_N16_z6.5_E0.870": (seed, "N16", 6.5, 0.87)
    for seed in (125907443, 125907459)
}
_PANELS = (
    "legacy",
    "structure",
    "endpoints",
    "blind",
    "epochs",
    "confirmation",
    "prospective_v2",
    "history_v2",
    "response_v3",
    "confirmation_v4",
    "power_v5",
    "spectrum_v6",
    "transfer_v6",
    "final_v7",
)
_PREDICTORS = {
    "native": "island_distilled_emulator",
    "topology": "island_topology_readout",
    "trajectory": "island_latent_trajectory",
}


def _cases(panel: str) -> dict:
    if panel not in _PANELS:
        raise ValueError(f"Unknown reference panel {panel!r}")
    return {
        "legacy": CASES,
        "structure": STRUCTURE_CASES,
        "endpoints": ENDPOINT_CASES,
        "blind": BLIND_CASES,
        "epochs": EPOCH_CASES,
        "confirmation": CONFIRMATION_CASES,
        "prospective_v2": PROSPECTIVE_CASES,
        "history_v2": HISTORY_CASES,
        "response_v3": RESPONSE_CASES,
        "confirmation_v4": CONFIRMATION_V4_CASES,
        "power_v5": POWER_V5_CASES,
        "spectrum_v6": SPECTRUM_V6_CASES,
        "transfer_v6": TRANSFER_V6_CASES,
        "final_v7": FINAL_V7_CASES,
    }[panel]


SCALES = (0.999, 0.99999, 1.0, 1.00001, 1.001)


def _native(case: tuple) -> tuple:
    seed, arm, z = case[:3]
    if arm == "N16":
        return data.pilot._draw(seed)
    source, capacity = epochs.native(
        z, arm, seed, yield_per_h=case[3] if z not in dict(epochs.EPOCHS) else None
    )
    if len(case) == 4:
        source = source * (case[3] * capacity.sum() / source.sum())
    return source, capacity


def _identity(case: tuple, q: int, s: np.ndarray, c: np.ndarray) -> dict:
    seed, arm, z = case[:3]
    ident = (
        data._identity(seed, q, s, c)
        if arm == "N16"
        else epochs._identity(seed, arm, z, q, s, c)
    )
    return {**ident, "yield_per_H": case[3]} if len(case) == 4 else ident


def _checkpoint(root: Path, case: tuple, order: int) -> Path:
    seed, arm, z = case[:3]
    if len(case) == 4:
        # These public directory names match the registered native acquisitions.
        for name, item in (
            STRUCTURE_CASES
            | ENDPOINT_CASES
            | BLIND_CASES
            | EPOCH_CASES
            | CONFIRMATION_CASES
            | PROSPECTIVE_CASES
            | HISTORY_CASES
            | RESPONSE_CASES
            | CONFIRMATION_V4_CASES
            | POWER_V5_CASES
            | SPECTRUM_V6_CASES
            | TRANSFER_V6_CASES
            | FINAL_V7_CASES
        ).items():
            if item == case:
                return root / name / f"d{order}"
        raise ValueError("Unregistered fixed-yield case")
    return root / f"seed{seed}" / f"z{z:g}_{arm}" / f"d{order}"


def _prepare(root: Path, case: tuple, order: int, threads: int) -> None:
    s, c = _native(case)
    folder = _checkpoint(root, case, order)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        teacher._solve_doses(
            s,
            c,
            case[2],
            2.0 * len(c),
            (8, order, 32),
            threads,
            folder,
            _identity(case, order, s, c),
            folded=True,
        )


def _reference(
    root: Path, case: tuple, order: int, s: np.ndarray, c: np.ndarray
) -> tuple:
    p = _checkpoint(root, case, order) / "checkpoint.npz"
    with np.load(p, allow_pickle=False) as src:
        state, ions = json.loads(str(src["state"])), src["ions"]
    digest = state.pop("checksum")
    if (
        state["completed"] != 32
        or state["identity"] != _identity(case, order, s, c)
        or digest != teacher._checksum(state)
        or teacher._digest(ions) != state["ions_sha256"]
        or ions.shape != c.shape
        or not np.all((ions >= 0) & (ions <= c))
    ):
        raise ValueError(f"Incorrect or incomplete reference at {p}")
    counts = np.array([state["escaped"], state["pending"]])
    if not np.all(np.isfinite(counts) & (counts >= 0)):
        raise ValueError(f"Invalid photon counts at {p}")
    emitted = s.sum(dtype=np.longdouble)
    if abs(emitted - ions.sum(dtype=np.longdouble) - counts.sum()) > 2e-10 * emitted:
        raise ValueError(f"Reference failed photon closure at {p}")
    return 1.0 - ions / c, float(counts.sum()), digest


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _implementation(model: dict, predictor: ModuleType = emulator) -> dict:
    parent = model
    while "parent" in parent:
        parent = parent["parent"]
    names = (
        predictor.__name__,
        emulator.__name__,
        f"{__package__}.{emulator._FIELDS[parent['field_name']]}",
        f"{__package__}.island_learned_inventory",
        "research.pc_analytic_emulator.late_candidate",
    )
    if predictor.__name__.endswith(".island_latent_trajectory"):
        names += (
            f"{__package__}.island_front_model",
            "research.pc_field_emulator.evaluation",
        )
    if "geometry" in model:
        names += (f"{__package__}.island_geometry_model",)
        if "response_inventory" in model["geometry"]:
            names += (f"{__package__}.island_response_model",)
            inventory = model["geometry"]["response_inventory"]
            if "crossfit" in inventory:
                names += (f"{__package__}.island_l256_reserve",)
            if "inverse" in inventory:
                names += (f"{__package__}.island_inverse_inventory",)
            if "activation" in inventory:
                names += (
                    f"{__package__}.island_exposure_inventory",
                    f"{__package__}.island_exposure",
                )
            if "tail" in inventory or "activation" in inventory:
                names += (
                    f"{__package__}.island_tail_inventory",
                    f"{__package__}.island_distilled_field",
                )
            if any(
                k in inventory for k in ("competition", "inverse", "tail", "activation")
            ):
                names += (
                    f"{__package__}.island_competition_inventory",
                    f"{__package__}.island_survival_inventory",
                )
            for key, module in (
                ("graph", "island_cubic_graph"),
                ("topology", "island_topology7"),
                ("exposure", "island_exposure"),
                ("competition_front", "island_competition_front"),
                ("competition_spectra", "island_competition_spectra"),
            ):
                if key in model["geometry"]:
                    names += (f"{__package__}.{module}",)
            if "survival" in inventory:
                names += (f"{__package__}.island_survival_inventory",)
            if "front_risk" in model["geometry"]:
                names += (f"{__package__}.island_front_risk",)
            if "aperture" in model["geometry"]:
                names += (f"{__package__}.island_aperture",)
        if "shadow" in model["geometry"]:
            names += (f"{__package__}.island_shadow_features",)
    if "conditional" in parent.get("inventory", {}):
        names += (f"{__package__}.island_conditional_inventory",)
    sources = {
        name: _hash(Path(importlib.util.find_spec(name).origin)) for name in names
    }
    if f"{__package__}.island_exposure" in names:
        from research.pc_matched import rt

        from . import island_exposure

        sources[rt.__name__] = _hash(Path(rt.__file__))
        sources["island_exposure.cpp"] = _hash(
            Path(island_exposure.__file__).with_suffix(".cpp")
        )
    if "horizon" in model.get("geometry", {}).get("response_inventory", {}).get(
        "activation", {}
    ):
        from . import island_horizon

        sources[island_horizon.__name__] = _hash(Path(island_horizon.__file__))
        sources["island_horizon.cpp"] = _hash(
            Path(island_horizon.__file__).with_suffix(".cpp")
        )
    return sources


def _forecast(
    root: Path, model: dict, *, panel: str = "legacy", predictor: ModuleType = emulator
) -> Path:
    directory = (root if panel == "legacy" else root / panel) / model["sha256"]
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / "freeze.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sources = _implementation(model, predictor)
        receipt_path = directory / "forecast.json"
        if receipt_path.exists():
            receipt = _receipt(receipt_path)
            if (
                receipt["model_sha256"] != model["sha256"]
                or receipt["runtime_sources"] != sources
            ):
                raise ValueError(
                    "Previous freeze used a different model or implementation"
                )
            return directory
        return _write_forecast(
            directory, model, sources, panel=panel, predictor=predictor
        )


def _write_forecast(
    directory: Path, model: dict, sources: dict, *, panel: str, predictor: ModuleType
) -> Path:
    forecasts = {}
    for name, case in _cases(panel).items():
        s, c = _native(case)
        fields, budgets, durations = [], [], []
        geom = {"redshift": case[2], "box_len": 2.0 * len(c), "periods": 8}
        sequence = (
            predictor.predict_scales(model, s, c, SCALES, **geom)
            if model.get("continuous")
            else None
        )
        for scale in SCALES:
            start = perf_counter()
            if sequence is None:
                x, diagnostics = predictor.predict(model, s * scale, c, **geom)
            else:
                x, diagnostics = next(sequence)
            durations.append(perf_counter() - start)
            fields.append(x)
            budgets.append(diagnostics["predicted_unabsorbed"])
        path = directory / f"{name}.npz"
        archive(
            path,
            xhi=fields,
            reserve=budgets,
            seconds=durations,
            shared_dose_knots=sequence is not None,
            scales=SCALES,
            source_sha256=teacher._digest(s),
            capacity_sha256=teacher._digest(c),
            model_sha256=model["sha256"],
        )
        forecasts[name] = _hash(path)
    if sources != _implementation(model, predictor):
        raise RuntimeError(
            "Inference source changed while predictions were being frozen"
        )
    receipt = {
        "panel": panel,
        "model_sha256": model["sha256"],
        "runtime_sources": sources,
        "files": forecasts,
    }
    write(
        directory / "forecast.json", {**receipt, "checksum": teacher._checksum(receipt)}
    )
    return directory


def _receipt(receipt_path: Path) -> dict:
    record = json.loads(receipt_path.read_text())
    receipt = {k: v for k, v in record.items() if k != "checksum"}
    if (
        teacher._checksum(receipt) != record.get("checksum")
        or receipt["files"].keys() != _cases(receipt.get("panel", "legacy")).keys()
    ):
        raise ValueError("Incomplete or changed forecast receipt")
    for name, digest in receipt["files"].items():
        path = receipt_path.parent / f"{name}.npz"
        if _hash(path) != digest:
            raise ValueError(f"Frozen forecast changed at {path}")
    return record


def _score(root: Path, receipt_path: Path) -> dict:
    receipt = _receipt(receipt_path)
    panel = receipt.get("panel", "legacy")
    check = receipt["checksum"]
    rows = {}
    for name, case in _cases(panel).items():
        path = receipt_path.parent / f"{name}.npz"
        s, c = _native(case)
        fine, budget, fine_sha = _reference(root, case, 1536, s, c)
        coarse, _, coarse_sha = _reference(root, case, 384, s, c)
        with np.load(path, allow_pickle=False) as saved:
            if (
                str(saved["source_sha256"]) != teacher._digest(s)
                or str(saved["capacity_sha256"]) != teacher._digest(c)
                or str(saved["model_sha256"]) != receipt["model_sha256"]
                or not np.array_equal(saved["scales"], SCALES)
            ):
                raise ValueError(f"Mismatched prediction at {path}")
            fields = saved["xhi"]
            result = study.assess(
                fields[2],
                fine,
                coarse,
                s,
                c,
                case[2],
                2.0 * len(c),
                {"predicted_unabsorbed": float(saved["reserve"][2])},
                budget,
            )
            result["response"] = study.response_metrics(fields)
            if "shared_dose_knots" in saved and bool(saved["shared_dose_knots"]):
                result["first_scale_seconds"] = float(saved["seconds"][0])
                result["amortized_seconds"] = float(np.mean(saved["seconds"]))
            else:
                result["median_seconds"] = float(np.median(saved["seconds"]))
        rows[name] = {
            **result,
            "fine_checkpoint_sha256": fine_sha,
            "coarse_checkpoint_sha256": coarse_sha,
        }
    contrasts = {
        (str(case[2]) if panel == "legacy" else name): _contrast(
            rows[name], rows[name.replace("_dense_", "_diffuse_")]
        )
        for name, case in _cases(panel).items()
        if case[1] == "dense"
    }
    return {
        "panel": panel,
        "forecast_checksum": check,
        "model_sha256": receipt["model_sha256"],
        "fields": rows,
        "scale_diagnostics": scale_diagnostics.summarize(rows.items()),
        "paired_source_placement": contrasts,
        "nominal_passed": sum(row["scientific_pass"] for row in rows.values()),
        "response_passed": sum(row["response"]["pass"] for row in rows.values()),
        "all_pass": all(
            row["scientific_pass"] and row["response"]["pass"] for row in rows.values()
        )
        and all(row["pass"] for row in contrasts.values()),
    }


def main(argv: list[str] | None = None) -> None:
    """Prepare native references, freeze predictions, or read both and score."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--references", type=Path, required=True)
    prepare.add_argument("--panel", choices=_PANELS, default="legacy")
    prepare.add_argument(
        "--case", action="append", help="Case identifier in the selected panel"
    )
    prepare.add_argument("--directions", choices=(384, 1536), type=int, action="append")
    prepare.add_argument("--threads", type=int, default=1, choices=range(1, 33))
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--panel", choices=_PANELS, default="legacy")
    freeze.add_argument("--predictor", default="native", choices=_PREDICTORS)
    freeze.add_argument("--model", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    score = sub.add_parser("score")
    score.add_argument("--references", type=Path, required=True)
    score.add_argument("--forecast", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "prepare":
        cases = _cases(args.panel)
        for name in args.case or cases:
            if name not in cases:
                parser.error(
                    f"Unknown case {name!r} for {args.panel}. Choose from {', '.join(cases)}"
                )
            for order in args.directions or (384, 1536):
                _prepare(args.references, cases[name], order, args.threads)
    elif args.action == "freeze":
        predictor = importlib.import_module(
            f".{_PREDICTORS[args.predictor]}", __package__
        )
        folder = _forecast(
            args.output,
            predictor.load(args.model),
            panel=args.panel,
            predictor=predictor,
        )
        print(folder / "forecast.json")  # noqa: T201
    else:
        if args.output.resolve() == args.forecast.resolve():
            parser.error("The score output must be separate from the forecast receipt")
        write(args.output, _score(args.references, args.forecast))
        print(args.output)  # noqa: T201


if __name__ == "__main__":
    main()
