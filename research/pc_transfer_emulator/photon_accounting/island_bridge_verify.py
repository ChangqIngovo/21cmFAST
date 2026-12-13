"""Verify a frozen topology-aware readout on independent synthetic pairs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import island_bridge_model as model
from . import island_priority_control as control


class Readout:
    """Expose the fixed controls and bridge variants to the common scorer."""

    MODES = model.MODES

    @staticmethod
    def predict_all(head: dict, state: dict) -> dict:
        """Predict from source and capacity only."""
        return model.predict_all(head, state)


def _case(key: tuple) -> tuple:
    """Generate both sparse labels after the encoder input is fixed."""
    return control._case(key, encoder=model)


def run(weights: Path, work: Path, *, start: int, count: int, workers: int) -> None:
    """Evaluate a locked bridge head on a new paired IC panel."""
    if work.exists() or start < 0 or count < 1 or not 1 <= workers <= 6:
        raise ValueError("Use a new directory, positive panel and one to six workers")
    head = json.loads(weights.read_text())
    if head.get("schema") != model.SCHEMA:
        raise ValueError("Use frozen bridge weights")
    keys = control._external(start, count)
    core, _ = control._activation_pairs(120, 12)
    training = [tuple(key) for key in head.get("training_ics", core)]
    with ProcessPoolExecutor(workers) as pool:
        cases = list(pool.map(_case, keys))
    control._panel(
        work,
        head,
        training,
        keys,
        cases,
        readout=Readout,
        schema="synthetic-bridge-independent-v1",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
