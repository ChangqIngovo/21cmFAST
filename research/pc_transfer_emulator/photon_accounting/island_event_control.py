"""Small periodic tests of neural activation models at fixed grid spacing.

Run one training and testing campaign per output directory. Both arms
of each IC are kept together. No halo-mass slope is fitted here.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_event_model as model
from . import island_priority_control as control


def _case(key: tuple, *, dimension: int) -> tuple:
    return control._case(key, dimension=dimension, encoder=model)


def run(
    work: Path, *, start: int, count: int, dimension: int, steps: int, workers: int
) -> None:
    """Train on ICs 16-19 and score a disjoint panel of paired concentrations.

    Parameters
    ----------
    work : Path
        Empty destination for weights, configuration and reports.
    start, count : int
        First test IC and number of ICs. Use a multiple of three for balanced yields.
    dimension : int
        Periodic cube side in grids, 8, 16 or 32.
    steps : int
        AdamW updates per learned residual.
    workers : int
        Concurrent single-threaded source calculations, 1 to 8.
    """
    if not 1 <= workers <= 8 or dimension not in (8, 16, 32) or steps < 1:
        raise ValueError("Invalid activation control configuration")
    train, keys = control._activation_pairs(start, count)
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("Select an empty control directory")
    build = partial(_case, dimension=dimension)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        samples = [(s, c[3]) for s, c in pool.map(build, train)]
        head = model.fit(samples, steps=steps)
        _save(work / "activation_model.json", head)
        _save(
            work / "config.json",
            {
                "schema": model.SCHEMA,
                "dimension": dimension,
                "steps": steps,
                "training": train,
                "testing": keys,
                "workers": workers,
            },
        )
        del samples
        control._panel(
            work / f"activation_{start}",
            head,
            train,
            keys,
            list(pool.map(build, keys)),
            readout=model,
            schema="synthetic-activation-control-v1",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--dimension", type=int, choices=(8, 16, 32), default=16)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--workers", type=int, default=2)
    run(**vars(parser.parse_args()))
