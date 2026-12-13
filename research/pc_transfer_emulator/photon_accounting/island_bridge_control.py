"""Fit and evaluate the topology-aware marginal-connection readout.

Training uses only 384-direction labels for ICs 16--63, with the added
blocks spanning four yields. Development uses ICs 120--131, while the
requested external block remains disjoint.
At inference the readout receives only source and capacity arrays.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_bridge_model as model
from . import island_bridge_verify as verify
from . import island_priority_control as control

ENERGY = 0.9551535
EXTRA_YIELDS = (0.90, 0.92, ENERGY, 0.98)
TRAINING = (
    [(i, arm, ENERGY) for i in range(16, 28) for arm in (-1, 1)]
    + [
        (i, arm, (0.92, ENERGY, 0.98)[(i - 28) % 3])
        for i in range(28, 40)
        for arm in (-1, 1)
    ]
    + [
        (i, arm, EXTRA_YIELDS[(i - 40) % len(EXTRA_YIELDS)])
        for i in range(40, 64)
        for arm in (-1, 1)
    ]
)
CARRY = json.loads(Path(__file__).with_name("carry_32_z65_v1.json").read_text())


def _train_case(key: tuple) -> tuple:
    """Generate one source-only state and its separate 384 label."""
    source, capacity = control.synthetic._source(*key)
    state = model.prepare(source, capacity)
    state["model"] = CARRY
    target = control.synthetic.trajectory.sparse_trajectory(
        source,
        capacity,
        redshift=6.5,
        box_len=64.0,
        periods=8,
        directions=384,
        stages=(0, 32),
        memory_mib=450,
    )["xhi_stages"][-1]
    return state, target


def fit(samples: list) -> dict:
    """Use controls selected only on the fixed development block."""
    head = model.fit(
        samples,
        penalty=100.0,
        clip=0.001,
        objective="residual",
        crossing=0.0005,
        detach_small=1,
        detach_large=128,
        detach_band=0.001,
        singleton_band=0.0005,
        singleton_penalty=10.0,
        singleton_margin=0.0,
        learned_singleton_band=0.001,
        support_gap=0.003,
        consensus_gap=0.05,
    )
    head["training_ics"] = [list(key) for key in TRAINING]
    head["development_ics"] = [
        list(key) for key in control._activation_pairs(120, 12)[1]
    ]
    head["purpose"] = (
        "Diagnose marginal neutral bridges; not a general validated emulator"
    )
    return head


def run(work: Path, *, start: int, count: int, workers: int) -> None:
    """Train once, then score development and independent paired panels."""
    if work.exists() or start < 132 or count < 1 or not 1 <= workers <= 6:
        raise ValueError("Use a new output, disjoint IC block and one to six workers")
    _, development = control._activation_pairs(120, 12)
    external = control._external(start, count)
    used = {i for i, _, _ in TRAINING + development}
    if used.intersection(i for i, _, _ in external):
        raise ValueError("External IC overlaps model development")
    work.mkdir(parents=True)
    _save(
        work / "split.json",
        {"training": TRAINING, "development": development, "external": external},
    )
    with ProcessPoolExecutor(workers) as pool:
        head = fit(list(pool.map(_train_case, TRAINING)))
        _save(work / "bridge.json", head)
        for label, keys in (
            ("development", development),
            (f"external_{start}", external),
        ):
            cases = list(pool.map(verify._case, keys))
            control._panel(
                work / label,
                head,
                TRAINING,
                keys,
                cases,
                readout=verify.Readout,
                schema="synthetic-bridge-control-v1",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
