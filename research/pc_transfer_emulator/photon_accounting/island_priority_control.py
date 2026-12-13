"""Reproduce the 32³ synthetic 8L priority study on a compute host.

Set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to one, then run
python -m research.pc_transfer_emulator.photon_accounting.island_priority_control OUTPUT --workers 4

The two source concentrations share the ordered controls' deterministic
source generator and sparse references. Neither arm has a halo-mass law.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_cached_study as study
from . import island_ordered_control as synthetic
from . import island_priority_model as model
from . import island_refine_model as refine
from . import island_refine_study as refined
from . import island_topology_report as topology

_ENERGY = 0.9551535


def _case(key: tuple, *, dimension: int = 32, encoder=model) -> tuple:
    """Build requested source views and generate separate sparse labels."""
    if dimension not in (8, 16, 32):
        raise ValueError("Expected 8, 16 or 32 grids per side")
    s, c = synthetic._source(*key)
    if dimension < 32:
        crop = slice(16 - dimension // 2, 16 + dimension // 2)
        s, c = (a[crop, crop, crop].copy() for a in (s, c))
        c /= c.mean()
        s *= key[2] * c.sum() / s.sum()
    refs = [
        synthetic.trajectory.sparse_trajectory(
            s,
            c,
            redshift=6.5,
            box_len=2.0 * dimension,
            directions=d,
            periods=8,
            stages=(0, 32),
            memory_mib=450,
        )["xhi_stages"][-1]
        for d in (96, 384)
    ]
    return encoder.prepare(s, c), (s, c, *refs)


def _panel(
    work: Path,
    head: dict,
    train: list,
    keys: list,
    tests: list,
    *,
    readout=model,
    schema: str = "synthetic-priority-control-v1",
) -> None:
    if {k[0] for k in train}.intersection(k[0] for k in keys):
        raise ValueError("Training and testing ICs overlap")
    if (
        len(tests) != len(keys)
        or len(keys) % 2
        or not keys
        or len({k[0] for k in keys}) != len(keys) // 2
    ):
        raise ValueError("Expected distinct complete paired ICs")
    for a, b in zip(keys[::2], keys[1::2], strict=True):
        if a[1] != -1 or b != (a[0], 1, a[2]):
            raise ValueError("Unpaired concentration or yield")
    dimension = len(tests[0][1][0])
    if any(any(x.shape != (dimension,) * 3 for x in case) for _, case in tests):
        raise ValueError("Inconsistent reference geometry")
    work.mkdir()
    folds = {}
    for offset in range(0, len(keys), 2):
        pairs = {mode: {} for mode in readout.MODES}
        for arm, (state, case) in zip(
            synthetic.experiment.ARMS, tests[offset : offset + 2], strict=True
        ):
            for name, (x, audit) in readout.predict_all(head, state).items():
                pairs[name][arm] = study._assess(x, audit, case)
        folds[str(keys[offset][0])] = {
            mode: {
                "fields": {a: study._summary(row) for a, row in pair.items()},
                "response": synthetic.transfer._responses(pair),
            }
            for mode, pair in pairs.items()
        }
    aggregate = study.summarize(folds)
    for mode, row in aggregate.items():
        fields = [f for fold in folds.values() for f in fold[mode]["fields"].values()]
        row["grid_errors"] = sum(f["grid"]["fp"] + f["grid"]["fn"] for f in fields)
        row["absolute_errors_above_0p1"] = sum(
            f["absolute_errors_above_0p1"] for f in fields
        )
    study.save_summary(
        work,
        {
            "schema": schema,
            "complete": True,
            "full_release_passed": False,
            "arm_meaning": "falling and rising label lower and higher source concentration only",
            "reference": "sparse_trajectory",
            "redshift": 6.5,
            "box_len_cMpc": 2.0 * dimension,
            "dimension": dimension,
            "periods": 8,
            "teacher_doses": 32,
            "training": train,
            "testing": keys,
            "folds": folds,
            "aggregate": aggregate,
            "by_slope": refined._by_slope(work, folds),
            "topology": topology.write_report(work, folds),
        },
    )


def _external(start: int, count: int) -> list:
    """Pair each unseen IC and balance the source yields."""
    if start < 140 or count < 3 or count % 3:
        raise ValueError("Use fresh ICs from 140 and positive multiples of three")
    return _pairs(start, count)


def _pairs(start: int, count: int) -> list:
    return [
        (i, j, (0.92, _ENERGY, 0.98)[(i - start) % 3])
        for i in range(start, start + count)
        for j in (-1, 1)
    ]


def _activation_pairs(start: int, count: int) -> tuple:
    if start == 120 and count == 12:
        # Reproduce the original development panel with the same yield order.
        keys = _pairs(start, count)
    else:
        keys = _external(start, count)
    train = [(i, arm, _ENERGY) for i in range(16, 20) for arm in (-1, 1)]
    return train, keys


def run(
    work: Path,
    *,
    workers: int = 4,
    external_start: int | None = None,
    external_count: int = 12,
) -> None:
    """Fit one shared parent and priority model and score two disjoint panels.

    Parameters
    ----------
    work : Path
        Empty output directory for control_model.json and both panels.
    workers : int
        Number of simultaneous single-threaded source and teacher calculations.
    external_start, external_count : int
        Optional extra confirmation panel, first IC and number of paired ICs.
    """
    if not 1 <= workers <= 8:
        raise ValueError("Use one to eight workers")
    external = (
        _external(external_start, external_count) if external_start is not None else []
    )
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("Select an empty control directory")
    train = [(i, j, _ENERGY) for i in range(16, 20) for j in (-1, 1)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        samples = [(state, case[3]) for state, case in pool.map(_case, train)]
        parent = refine.fit(synthetic.model.fit(samples), samples)
        head = model.fit(parent, samples)
        _save(work / "control_model.json", head)
        for label, indices in (
            ("development", range(120, 125)),
            ("confirmation", range(125, 132)),
        ):
            keys = [
                (i, j, (0.92, _ENERGY, 0.98)[(i - 120) % 3])
                for i in indices
                for j in (-1, 1)
            ]
            _panel(work / label, head, train, keys, list(pool.map(_case, keys)))
        if external:
            _panel(
                work / f"external_{external_start}",
                head,
                train,
                external,
                list(pool.map(_case, external)),
            )


def pilot(
    work: Path,
    *,
    start: int,
    count: int,
    workers: int,
    dimension: int = 16,
    steps: int = 300,
) -> None:
    """Run a separate low-cost paired screening study on smaller crops.

    Parameters
    ----------
    work : Path
        New result directory for the model and scores.
    start, count : int
        First held-out IC and total number of paired held-out ICs.
    workers : int
        Simultaneous single-threaded workers, between one and eight.
    dimension : int
        Number of grids per side, either eight or sixteen.
    steps : int
        Fixed update count per neural fit in this pilot only.
    """
    if not 1 <= workers <= 8 or dimension not in (8, 16) or steps < 1:
        raise ValueError("Invalid pilot configuration")
    keys = _external(start, count)
    train = [(i, j, _ENERGY) for i in range(16, 20) for j in (-1, 1)]
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("Select an empty control directory")
    build = partial(_case, dimension=dimension)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        samples = [(state, case[3]) for state, case in pool.map(build, train)]
        parent = refine.fit(
            synthetic.model.fit(samples, steps=steps), samples, steps=steps
        )
        head = model.fit(parent, samples, steps=steps)
        head["synthetic_pilot"] = {
            "dimension": dimension,
            "steps": steps,
            "training": train,
        }
        _save(work / "pilot_model.json", head)
        _panel(work / f"pilot_{start}", head, train, keys, list(pool.map(build, keys)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--external-start", type=int)
    parser.add_argument("--external-count", type=int, default=12)
    parser.add_argument("--pilot", type=int, choices=(8, 16))
    parser.add_argument("--pilot-steps", type=int, default=300)
    args = parser.parse_args()
    if args.pilot is not None:
        if args.external_start is None:
            parser.error("Give a fresh --external-start for the pilot")
        pilot(
            args.work,
            start=args.external_start,
            count=args.external_count,
            workers=args.workers,
            dimension=args.pilot,
            steps=args.pilot_steps,
        )
        raise SystemExit(0)
    run(
        args.work,
        workers=args.workers,
        external_start=args.external_start,
        external_count=args.external_count,
    )
