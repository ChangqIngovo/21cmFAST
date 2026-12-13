"""Paired training-size and update-count ablation for the finite readout.

The inventory and other networks stay fixed at the eight-field pilot fit.
Only the finite residual sees additional fields or more updates. The extra
fields span two other yields, so training size and yield coverage covary.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_priority_control as control
from . import island_priority_model as model


def _training() -> list:
    return [(i, j, control._ENERGY) for i in range(16, 20) for j in (-1, 1)] + [
        (i, j, (0.92, 0.98)[i % 2]) for i in range(20, 28) for j in (-1, 1)
    ]


def _factor(base: dict, train: list, samples: list, n: int, steps: int) -> dict:
    if (
        n not in (8, 24)
        or steps not in (300, 1800)
        or len(samples) != len(train)
        or train != _training()
    ):
        raise ValueError("Expected the registered paired training design")
    finite = model._train(
        [({**s, "weak": s["finite"]}, y) for s, y in samples[:n]], True, steps
    )
    return {
        **base,
        "finite": finite,
        "factorial": {
            "dimension": 16,
            "fixed_training": train[:8],
            "fixed_steps": 300,
            "finite_training": train[:n],
            "finite_steps": steps,
        },
    }


def run(work: Path, *, workers: int = 2, start: int = 200, count: int = 12) -> None:
    """Run the four finite fits using identical test data and frozen controls.

    Parameters
    ----------
    work : Path
        A new output directory for model weights and four paired reports.
    workers : int
        Single-threaded source and reference workers.
    start, count : int
        First test IC and number of paired ICs. Each IC contributes two arms.
    """
    if not 1 <= workers <= 8:
        raise ValueError("Choose between one and eight workers")
    keys = control._external(start, count)
    train = _training()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("Select an empty factorial directory")
    build = partial(control._case, dimension=16)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        samples = [(s, c[3]) for s, c in pool.map(build, train)]
        jobs = [pool.submit(build, k) for k in keys]
        fixed = samples[:8]
        parent = control.refine.fit(
            control.synthetic.model.fit(fixed, steps=300), fixed, steps=300
        )
        base = model.fit(parent, fixed, steps=300)
        heads = {}
        for n in (8, 24):
            for steps in (300, 1800):
                name = f"n{n}t{steps}"
                head = _factor(base, train, samples, n, steps)
                heads[name] = head
                _save(work / f"{name}.json", head)
        tests = [task.result() for task in jobs]
    for name, head in heads.items():
        control._panel(
            work / name, head, head["factorial"]["finite_training"], keys, tests
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--start", type=int, default=200)
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    run(args.work, workers=args.workers, start=args.start, count=args.count)
