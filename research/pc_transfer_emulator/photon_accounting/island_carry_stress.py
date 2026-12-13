"""Independent yield extrapolation for the locked carry models on 32³ cubes."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import island_carry_control as main

YIELDS = (0.84, 0.90, 0.995)
MODES = tuple(k for k in main.model.MODES if not k.startswith("start"))


def panel(start: int, count: int) -> list:
    """Cycle through yields outside the 0.92 to 0.98 training interval."""
    return [
        (i, j, YIELDS[(i - start) % len(YIELDS)])
        for i, j, _ in main.control._external(start, count)
    ]


def _case(key: tuple) -> tuple:
    source, capacity = main.control.synthetic._source(*key)
    state = main.model.prepare(source, capacity, modes=MODES)
    state["inputs"] = source, capacity
    labels = tuple(
        main.control.synthetic.trajectory.sparse_trajectory(
            source,
            capacity,
            redshift=6.5,
            box_len=64.0,
            periods=8,
            directions=d,
            stages=(0, 32),
            memory_mib=850,
        )["xhi_stages"][-1]
        for d in (96, 384)
    )
    return state, (source, capacity, *labels)


class Readout:
    """Lock both models and direct controls before reading any test labels."""

    MODES = (*MODES, "directSmall", "directExpanded")

    @staticmethod
    def predict_all(head: dict, state: dict) -> dict:
        """Use only the registered graph features and native inputs."""
        out = main.model._decode(head, state, MODES)
        for k in ("directSmall", "directExpanded"):
            out[k] = main.direct.predict(head[k], *state["inputs"])
        return out


def run(weights: Path, work: Path, *, start: int, count: int, workers: int) -> None:
    """Evaluate a new paired panel without training.

    Parameters
    ----------
    weights : Path
        Full carry.json from the development runner.
    work : Path
        New directory for the separate extrapolation report.
    start, count : int
        External IC start and count, disjoint from all earlier reports.
    workers : int
        Number of independent single-threaded cases.
    """
    if work.exists() or not 1 <= workers <= 6:
        raise ValueError("Use a new directory and one to six workers")
    head = json.loads(weights.read_text())
    if head.get("schema") != main.model.SCHEMA or not {
        "directSmall",
        "directExpanded",
    }.issubset(head):
        raise ValueError("Use the full fitted carry model")
    keys = panel(start, count)
    core, extra, _, _ = main.panels(start, count)
    split = weights.with_name("split.json")
    if split.exists():
        used = {
            i for rows in json.loads(split.read_text()).values() for i, _, _ in rows
        }
        if used.intersection(i for i, _, _ in keys):
            raise ValueError("External IC was used by the earlier study")
    with ProcessPoolExecutor(workers) as pool:
        cases = list(pool.map(_case, keys))
    main.control._panel(
        work,
        head,
        core + extra,
        keys,
        cases,
        readout=Readout,
        schema="synthetic-carry-stress-v1",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--workers", type=int, default=2)
    run(**vars(parser.parse_args()))
