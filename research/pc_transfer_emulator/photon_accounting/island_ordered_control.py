"""Small periodic controls for the 8L onset model, separate from native validation.

Use run on a compute host. These two synthetic source concentrations have
no halo-mass law. Their difference does not measure the physical fesc slope.
Labels come from the approximate sparse solver with logarithmic arrival bins.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_cached_study as study
from . import island_ordered_model as model
from . import island_static_experiment as experiment
from . import island_static_transfer as transfer
from . import island_trajectory_data as trajectory


def _source(
    index: int, concentration: int, energy: float, *, dimension: int = 32
) -> tuple:
    if dimension not in (32, 64):
        raise ValueError("Unsupported synthetic dimension")
    rng = np.random.default_rng(6084004 + 17 * index)
    white = rng.normal(size=(dimension,) * 3)

    def contrast(width: float) -> np.ndarray:
        x = gaussian_filter(white, width, mode="wrap")
        return (x - x.mean()) / x.std()

    long, short = contrast(2.1), contrast(0.65)
    density = np.exp(0.23 * long + 0.18 * short)
    density /= density.mean()
    bias = np.exp(1.3 * long + 0.5 * short)
    counts = rng.poisson(0.18 * bias / bias.mean())
    source = counts * (1 + np.maximum(short, 0)) * 0.5 + 0.01 * bias / bias.mean()
    source *= np.exp(0.45 * long * concentration)
    source *= energy * density.sum() / source.sum()
    return source, density


def _case(key: tuple) -> tuple:
    i, concentration, energy = key
    s, c = _source(i, concentration, energy)
    refs = []
    for d in (96, 384):
        labels = trajectory.sparse_trajectory(
            s,
            c,
            redshift=6.5,
            box_len=64.0,
            directions=d,
            periods=8,
            stages=(0, 32),
            memory_mib=450,
        )
        refs.append(labels["xhi_stages"][-1])
    f, rate = model.prepare(s, c)
    control = model.ordered.prepare(s, c, directions=96, min_fraction=model.FRACTION)
    return {96: control, 384: f, "rate": rate}, (s, c, *refs)


def _refine_cases(energy: float) -> list[tuple]:
    """Return two disjoint holdout panels with balanced yields."""
    return [
        (start + i, arm, (0.92, energy, 0.98)[i % 3])
        for start in (50, 60)
        for i in range(6)
        for arm in (-1, 1)
    ]


def _topology_cases(energy: float, *, confirmation: bool = False) -> list[tuple]:
    """Reserve 24 paired ICs and a further 12 for confirmation at three yields."""
    return [
        (i, arm, (0.92, energy, 0.98)[(i - 70) % 3])
        for i in (range(94, 106) if confirmation else range(70, 94))
        for arm in (-1, 1)
    ]


def run(
    work: Path,
    *,
    training_energy: float,
    workers: int = 4,
    refine: bool = False,
    topology: bool = False,
    confirmation: bool = False,
) -> None:
    """Train on four ICs at one yield and score independent ICs at different yields.

    Parameters
    ----------
    work : Path
        Empty output directory on a compute host.
    training_energy : float
        Photons per hydrogen atom for the training cases and the central test pair.
    workers : int
        Number of independent single-threaded reference and encoding processes.
        Set BLAS to one thread per process before running.
    refine : bool
        Use paired refinement controls on twelve additional ICs in place of
        the original five. All options use the same parent training set.
    topology : bool
        Fit the refinement and topology models and run 24 new paired ICs.
        This selects a separate evaluation panel from refine.
    confirmation : bool
        With topology, select a further twelve paired ICs for confirmation.
    """
    if not 0.94 < training_energy < 0.97 or not 1 <= workers <= 8:
        raise ValueError("Invalid energy or worker count")
    if confirmation and not topology:
        raise ValueError("Confirmation requires topology controls")
    if refine and topology:
        raise ValueError("Choose exactly one control panel")
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("Select an empty control directory")
    energies = (0.92, 0.94, training_energy, 0.97, 0.98)
    training = [(i, j, training_energy) for i in range(16, 20) for j in (-1, 1)]
    testing = [(i, j, e) for i, e in enumerate(energies, 40) for j in (-1, 1)]
    readout = model
    schema = "synthetic-ordered-control-v1"
    if topology:
        from . import island_refine_model, island_topology_model, island_topology_report

        readout = island_topology_model
        testing = _topology_cases(training_energy, confirmation=confirmation)
        schema = "synthetic-topology-control-v1"
    elif refine:
        from . import island_refine_model

        readout = island_refine_model
        testing = _refine_cases(training_energy)
        schema = "synthetic-refinement-control-v1"
    with ProcessPoolExecutor(max_workers=workers) as pool:
        train = list(pool.map(_case, training))
        samples = [(states, case[3]) for states, case in train]
        head = model.fit(samples)
        if refine or topology:
            head = island_refine_model.fit(head, samples)
        if topology:
            head = readout.fit(head, samples)
        _save(work / "control_model.json", head)
        tests = list(pool.map(_case, testing))
    folds = {}
    for offset in range(0, len(testing), 2):
        pairs = {name: {} for name in readout.MODES}
        for arm, (state, case) in zip(
            experiment.ARMS, tests[offset : offset + 2], strict=True
        ):
            for name, (x, audit) in readout.predict_all(head, state).items():
                pairs[name][arm] = study._assess(x, audit, case)
        folds[str(testing[offset][0])] = {
            name: {
                "fields": {arm: study._summary(row) for arm, row in pair.items()},
                "response": transfer._responses(pair),
            }
            for name, pair in pairs.items()
        }
    if topology:
        island_topology_report.write_report(work, folds)
    study.save_summary(
        work,
        {
            "schema": schema,
            "complete": True,
            "arm_meaning": "falling and rising label lower and higher concentration only",
            "training": training,
            "testing": testing,
            "folds": folds,
            "aggregate": study.summarize(folds),
            "full_release_passed": False,
        },
    )
