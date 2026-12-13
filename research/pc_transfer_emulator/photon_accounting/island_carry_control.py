"""Ablate time ordering, next-dose absorption and expanded training support.

Synthesize independent 32³ input pairs at z=6.5 and 2 cMpc per grid.
The two synthetic source concentrations do not define a physical slope.
Only the 384 trajectory is needed for training. Both 96 and 384 are used
for evaluation. Neither is passed to an encoder.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_carry_model as model
from . import island_mixed_direct as direct
from . import island_priority_control as control


def panels(start: int, count: int) -> tuple:
    """Generate the fixed nested training sets, development and external panels."""
    core, dev = control._activation_pairs(120, 12)
    extra = [
        (i, arm, 0.92 if i % 2 == 0 else 0.98) for i in range(20, 28) for arm in (-1, 1)
    ]
    return core, extra, dev, control._external(start, count)


def _train_case(key: tuple) -> tuple:
    s, c = control.synthetic._source(*key)
    state = model.prepare(s, c, modes=model.TRAINED)
    target = control.synthetic.trajectory.sparse_trajectory(
        s,
        c,
        redshift=6.5,
        box_len=64.0,
        periods=8,
        directions=384,
        stages=(0, 32),
        memory_mib=450,
    )["xhi_stages"][-1]
    return state, (s, c, target)


class _Views:
    @staticmethod
    def prepare(source, capacity):
        return {**model.prepare(source, capacity), "inputs": (source, capacity)}


class Readout:
    """Compare both nested training sets with graph-free neural controls."""

    MODES = (*model.MODES, "directSmall", "directExpanded")

    @staticmethod
    def predict_all(head: dict, state: dict) -> dict:
        """Use input grids alone for both direct controls."""
        out = model.predict_all(head, state)
        for k in ("directSmall", "directExpanded"):
            out[k] = direct.predict(head[k], *state["inputs"])
        return out


def fit(core: list, extra: list, *, steps: int = 1800) -> dict:
    """Train from a four-IC block and eight added ICs, in panel order."""
    control_file = Path(__file__).with_name("activation_32_z65.json").read_bytes()

    def rows(group):
        return [(s, case[2]) for s, case in group]

    head = model.fit(json.loads(control_file), rows(core), rows(extra), steps=steps)
    head["control_sha256"] = hashlib.sha256(control_file).hexdigest()
    for k, group in (("directSmall", core), ("directExpanded", core + extra)):
        head[k] = direct.fit([case for _, case in group], steps=steps)
    return head


def run(work: Path, *, start: int, count: int, workers: int) -> None:
    """Run the experiment with one BLAS and OpenMP thread per worker.

    Parameters
    ----------
    work : Path
        New directory for fitted readouts, split keys and both reports.
    start, count : int
        External IC start and count, balanced over three yields.
    workers : int
        Number of simultaneous fields.
    """
    core, extra, dev, external = panels(start, count)
    if type(workers) is not int or not 1 <= workers <= 6:
        raise ValueError("Choose one to six workers")
    work.mkdir(parents=True)
    _save(
        work / "split.json",
        {"small": core, "added": extra, "development": dev, "external": external},
    )
    with ProcessPoolExecutor(workers) as pool:
        train = list(pool.map(_train_case, core + extra))
        head = fit(train[: len(core)], train[len(core) :])
        del train
        _save(work / "carry.json", head)
        for label, keys in (("development", dev), (f"external_{start}", external)):
            cases = list(pool.map(_case, keys))
            control._panel(
                work / label,
                head,
                core + extra,
                keys,
                cases,
                readout=Readout,
                schema="synthetic-carry-v1",
            )
            del cases


def _case(key: tuple) -> tuple:
    return control._case(key, encoder=_Views)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
