"""Recheck frozen activation weights at new yields or with native labels."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_cached_study as study
from . import island_event_control as experiment
from . import island_event_model as model
from . import island_priority_control as control
from . import island_trajectory_data as trajectory


def _load(path: Path) -> tuple:
    data = path.read_bytes()
    head = json.loads(data)
    if head.get("schema") != model.SCHEMA:
        raise ValueError("Expected frozen activation weights")
    return head, hashlib.sha256(data).hexdigest()


def stress_keys() -> list:
    """Extend yields on fresh paired 16-cubed fields at the same redshift."""
    return [
        (i, j, (0.8, 0.88, 0.99, 0.998)[(i - 290) % 4])
        for i in range(290, 302)
        for j in (-1, 1)
    ]


def stress(weights: Path, work: Path, *, workers: int) -> None:
    """Reuse fixed 16-cubed weights on twelve new ICs, without refitting."""
    if not 1 <= workers <= 8 or work.exists():
        raise ValueError("Use 1-8 workers and a fresh output directory")
    head, digest = _load(weights)
    keys = stress_keys()
    train, _ = control._activation_pairs(270, 12)
    build = partial(experiment._case, dimension=16)
    work.mkdir(parents=True)
    _save(work / "weights.json", {"sha256": digest, "schema": model.SCHEMA})
    with ProcessPoolExecutor(max_workers=workers) as pool:
        control._panel(
            work / "stress290",
            head,
            train,
            keys,
            list(pool.map(build, keys)),
            readout=model,
            schema="synthetic-activation-control-v1",
        )


def native(
    weights: Path, work: Path, *, ic: int, arm: int, energy: float, threads: int
) -> None:
    """Check a single synthetic 32-cubed coeval with native stability labels.

    Parameters
    ----------
    weights : Path
        Frozen activation_model.json from the registered IC 16-19 fit.
    work : Path
        Dedicated directory for verified native checkpoints and the final score.
    ic, arm : int
        Held-out IC and source concentration (-1 or 1).
    energy : float
        Total photons per H.
    threads : int
        Threads for the native reference only.
    """
    if ic < 120 or arm not in (-1, 1) or not 0 < energy < 1 or not 1 <= threads <= 32:
        raise ValueError(
            "Expected a held-out IC, valid concentration, yield and threads"
        )
    if (work / "field.json").exists():
        raise ValueError("Completed output exists")
    head, digest = _load(weights)
    work.mkdir(parents=True, exist_ok=True)
    s, c = control.synthetic._source(ic, arm, energy)
    start = perf_counter()
    predictions = model.predict_all(head, model.prepare(s, c))
    elapsed = perf_counter() - start
    labels = [
        trajectory.native_trajectory(
            s,
            c,
            redshift=6.5,
            box_len=64.0,
            periods=8,
            directions=d,
            work=work / f"native{ic}_{arm}_{d}",
            threads=threads,
        )["xhi_stages"][-1]
        for d in (96, 384)
    ]
    scores = {
        k: study._summary(study._assess(x, audit, (s, c, *labels)))
        for k, (x, audit) in predictions.items()
    }
    _save(
        work / "field.json",
        {
            "schema": "activation-native-coeval-v1",
            "weights_sha256": digest,
            "ic": ic,
            "arm": arm,
            "yield_per_H": energy,
            "full_release_passed": False,
            "native_sha256": [hashlib.sha256(x.tobytes()).hexdigest() for x in labels],
            "all_model_seconds": elapsed,
            "scores": scores,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("work", type=Path)
    choices = parser.add_subparsers(dest="task", required=True)
    case = choices.add_parser("native")
    case.add_argument("--ic", type=int, required=True)
    case.add_argument("--arm", type=int, choices=(-1, 1), required=True)
    case.add_argument("--energy", type=float, required=True)
    case.add_argument("--threads", type=int, default=1)
    choices.add_parser("stress").add_argument("--workers", type=int, default=2)
    options = vars(parser.parse_args())
    (native if options.pop("task") == "native" else stress)(**options)
