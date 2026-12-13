"""Paired angular ablation for 32-cubed synthetic 8L fields.

One training split for every fit. Run in a fresh output directory with
one BLAS/OpenMP thread per worker. Concentration is a synthetic source
transform. It has no halo-mass interpretation.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_mixed_direct as direct
from . import island_mixed_model as model
from . import island_priority_control as control

MODES = ("directNN", *model.MODES)


def panels(start: int, count: int) -> tuple:
    """Return paired training, development and external confirmation keys."""
    train = [(i, j, control._ENERGY) for i in range(16, 20) for j in (-1, 1)]
    return train, control._pairs(120, 6), control._external(start, count)


class _Training:
    @staticmethod
    def prepare(source: np.ndarray, capacity: np.ndarray) -> dict:
        return model.prepare(source, capacity, modes=tuple(model.LIMITS))


class _Evaluation:
    @staticmethod
    def prepare(source: np.ndarray, capacity: np.ndarray) -> dict:
        return {**model.prepare(source, capacity), "inputs": (source, capacity)}


class Readout:
    """Compare a direct network, single-order and mixed angular models."""

    MODES = MODES

    @staticmethod
    def predict_all(head: dict, state: dict) -> dict:
        """Keep the direct baseline independent of any activation features."""
        return {
            "directNN": direct.predict(head["direct"], *state["inputs"]),
            **model.predict_all(head, state),
        }


def fit(samples: list, *, steps: int = 1800) -> dict:
    """Train on the prescribed eight fields and keep the old weights fixed."""
    path = Path(__file__).with_name("activation_32_z65.json")
    data = path.read_bytes()
    head = model.fit(
        json.loads(data), [(s, case[3]) for s, case in samples], steps=steps
    )
    head["parent_sha256"] = hashlib.sha256(data).hexdigest()
    head["direct"] = direct.fit([(c[0], c[1], c[3]) for _, c in samples], steps=steps)
    return head


def run(work: Path, *, start: int, count: int, workers: int) -> None:
    """Reproduce the fixed-grid mixed quadrature experiment.

    Parameters
    ----------
    work : Path
        Empty directory for fitted parameters and two reports.
    start, count : int
        First unused external IC and number of paired ICs, a multiple of three.
    workers : int
        Simultaneous single-threaded field calculations.
    """
    train, dev, external = panels(start, count)
    if not 1 <= workers <= 6:
        raise ValueError("Choose one to six workers")
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("Use a fresh output directory")
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(partial(control._case, encoder=_Training), train))
        head = fit(data)
        _save(work / "mixed.json", head)
        del data
        for panel, keys in (("development", dev), (f"confirmation_{start}", external)):
            cases = list(pool.map(partial(control._case, encoder=_Evaluation), keys))
            control._panel(
                work / panel,
                head,
                train,
                keys,
                cases,
                readout=Readout,
                schema="synthetic-mixed-activation-v1",
            )
            del cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
