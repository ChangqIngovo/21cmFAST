"""Compare a frozen native-input emulator with independent finite-pulse teacher fields.

Two 16³ late coevals and three epochs of paired 8³ source placements have fixed
seeds. Reference transport, forecast generation, and scoring are separate CLI
actions. Freeze the predictions before inspecting either reference field.
"""

import argparse
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from research.pc_transfer_emulator.validated.run import archive, write

from . import final_teacher_check as teacher
from . import island_distilled_emulator as emulator
from . import island_multifidelity_data as data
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
SCALES = (0.999, 0.99999, 1.0, 1.00001, 1.001)


def _native(case: tuple) -> tuple:
    seed, arm, z = case
    return data.pilot._draw(seed) if arm == "N16" else epochs.native(z, arm, seed)


def _identity(case: tuple, q: int, s: np.ndarray, c: np.ndarray) -> dict:
    seed, arm, z = case
    if arm == "N16":
        return data._identity(seed, q, s, c)
    return epochs._identity(seed, arm, z, q, s, c)


def _checkpoint(root: Path, case: tuple, order: int) -> Path:
    seed, arm, z = case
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


def _implementation(model: dict) -> dict:
    names = (
        emulator.__name__,
        f"{__package__}.{emulator._FIELDS[model['field_name']]}",
        f"{__package__}.island_learned_inventory",
        "research.pc_analytic_emulator.late_candidate",
    )
    return {name: _hash(Path(importlib.util.find_spec(name).origin)) for name in names}


def _forecast(root: Path, model: dict) -> Path:
    directory = root / model["sha256"]
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / "freeze.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sources = _implementation(model)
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
        return _write_forecast(directory, model, sources)


def _write_forecast(directory: Path, model: dict, sources: dict) -> Path:
    forecasts = {}
    for name, case in CASES.items():
        s, c = _native(case)
        fields, budgets, durations = [], [], []
        for scale in SCALES:
            start = perf_counter()
            x, diagnostics = emulator.predict(
                model,
                s * scale,
                c,
                redshift=case[2],
                box_len=2.0 * len(c),
                periods=8,
            )
            durations.append(perf_counter() - start)
            fields.append(x)
            budgets.append(diagnostics["predicted_unabsorbed"])
        path = directory / f"{name}.npz"
        archive(
            path,
            xhi=fields,
            reserve=budgets,
            seconds=durations,
            scales=SCALES,
            source_sha256=teacher._digest(s),
            capacity_sha256=teacher._digest(c),
            model_sha256=model["sha256"],
        )
        forecasts[name] = _hash(path)
    if sources != _implementation(model):
        raise RuntimeError(
            "Inference source changed while predictions were being frozen"
        )
    receipt = {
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
        or receipt["files"].keys() != CASES.keys()
    ):
        raise ValueError("Incomplete or changed forecast receipt")
    for name, digest in receipt["files"].items():
        path = receipt_path.parent / f"{name}.npz"
        if _hash(path) != digest:
            raise ValueError(f"Frozen forecast changed at {path}")
    return record


def _score(root: Path, receipt_path: Path) -> dict:
    receipt = _receipt(receipt_path)
    check = receipt["checksum"]
    rows = {}
    for name, case in CASES.items():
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
            result["median_seconds"] = float(np.median(saved["seconds"]))
        rows[name] = {
            **result,
            "fine_checkpoint_sha256": fine_sha,
            "coarse_checkpoint_sha256": coarse_sha,
        }
    contrasts = {
        str(z): _contrast(
            rows[f"94789061_dense_z{z:g}"], rows[f"94789061_diffuse_z{z:g}"]
        )
        for z in (6.5, 7.0, 5.0)
    }
    return {
        "forecast_checksum": check,
        "model_sha256": receipt["model_sha256"],
        "fields": rows,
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
    prepare.add_argument("--case", choices=CASES, action="append")
    prepare.add_argument("--directions", choices=(384, 1536), type=int, action="append")
    prepare.add_argument("--threads", type=int, default=1, choices=range(1, 33))
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--model", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    score = sub.add_parser("score")
    score.add_argument("--references", type=Path, required=True)
    score.add_argument("--forecast", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "prepare":
        for name in args.case or CASES:
            for order in args.directions or (384, 1536):
                _prepare(args.references, CASES[name], order, args.threads)
    elif args.action == "freeze":
        print(_forecast(args.output, emulator.load(args.model)) / "forecast.json")
    else:
        if args.output.resolve() == args.forecast.resolve():
            parser.error("The score output must be separate from the forecast receipt")
        write(args.output, _score(args.references, args.forecast))
        print(args.output)


if __name__ == "__main__":
    main()
