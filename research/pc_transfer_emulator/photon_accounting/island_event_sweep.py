"""Train multiple residual networks on identical all-emitter activation inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.special import expit

from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_event_model as model
from . import island_priority_control as control

SCHEMA = "activation-weight-screen-v2"
# Width, smooth-L1 scale, near-threshold weight amplitude, updates, RNG seed.
DESIGNS = {
    "referenceNet": (24, 0.002, 1.0, 1800, 71250),
    "uniformNet": (24, 0.002, 0.0, 1800, 71250),
    "weightedNet": (24, 0.002, 6.0, 1800, 71250),
    "sharpNet": (24, 0.00025, 1.0, 1800, 71250),
    "narrowNet": (12, 0.002, 1.0, 1800, 71250),
    "wideNet": (48, 0.002, 1.0, 1800, 71250),
    "longNet": (24, 0.002, 1.0, 5400, 71250),
    "repeatNet": (24, 0.002, 1.0, 1800, 71251),
}
QUANTILES = {f"q{q}": q / 100 for q in (10, 20, 30, 40, 50)}
MODES = ("uncorrected", *DESIGNS, "seedMean", "medianNet", *QUANTILES)


def _window(x: np.ndarray) -> np.ndarray:
    high = np.maximum.reduce(
        [np.roll(x, sign, axis) for sign in (-1, 1) for axis in range(3)]
    )
    return np.exp(-0.5 * ((x - 0.9) / 0.02) ** 2) * expit((0.9 - high) / 0.01)


def _calibration(samples: list) -> dict:
    # Estimate the asymmetric error distribution from a baseline that
    # has no fitted parameters. Test labels never determine these offsets.
    weights, residuals = [], []
    for s, y in samples:
        x, _ = model.parent._project(
            s[384],
            model.parent._bounded(s, "eventAll"),
            s["eventAll_ledger"]["exit_per_H"],
        )
        weights.append(_window(x).ravel())
        residuals.append((y - x).ravel())
    w, r = np.concatenate(weights), np.concatenate(residuals)
    if w.sum() < 1:
        return dict.fromkeys(QUANTILES, 0.0)
    order = np.argsort(r, kind="stable")
    cdf = np.cumsum(w[order])
    return {
        name: float(r[order[np.searchsorted(cdf, cdf[-1] * q)]])
        for name, q in QUANTILES.items()
    }


class _AllEmitters:
    @staticmethod
    def prepare(source: np.ndarray, capacity: np.ndarray) -> dict:
        return model.prepare(source, capacity, modes=("eventAll",))


def fit(samples: list) -> dict:
    """Use the same training ICs and features for every design."""
    rows = [({**s, "weak": s["eventAll"]}, y) for s, y in samples]
    if not rows:
        raise ValueError("No training samples")
    return {
        "schema": SCHEMA,
        "calibration": _calibration(samples),
        "designs": {k: list(v) for k, v in DESIGNS.items()},
        "heads": {
            name: model.parent._train(
                rows, True, steps, width=width, smooth=smooth, factor=factor, seed=seed
            )
            for name, (width, smooth, factor, steps, seed) in DESIGNS.items()
        },
    }


def predict_all(head: dict, state: dict) -> dict:
    """Reconcile each candidate with the same independently encoded inventory."""
    if (
        head.get("schema") != SCHEMA
        or head.get("designs") != {k: list(v) for k, v in DESIGNS.items()}
        or set(head["heads"]) != set(DESIGNS)
        or set(head["calibration"]) != set(QUANTILES)
    ):
        raise ValueError("Unexpected weight study")
    view = {**state, "weak": state["eventAll"]}
    raw = {k: model.parent._correct(head["heads"][k], view, True) for k in DESIGNS}
    pool = np.stack(list(raw.values()))
    raw["medianNet"] = np.median(pool, axis=0)
    raw["seedMean"] = 0.5 * (raw["referenceNet"] + raw["repeatNet"])
    raw["uncorrected"] = model.parent._bounded(state, "eventAll")
    inventory = state["eventAll_ledger"]["exit_per_H"]
    if not np.isfinite(inventory) or not 0 <= inventory <= state[384].energy + 1e-12:
        raise ValueError("Invalid exit flux")
    f = state[384]
    out = {k: model.parent._project(f, raw[k], inventory) for k in MODES if k in raw}
    x = out["referenceNet"][0]
    window = _window(x)
    for k in QUANTILES:
        adjusted = np.clip(x + window * head["calibration"][k], 0, f.upper)
        out[k] = model.parent._project(f, adjusted, inventory)
    return out


class _Readout:
    MODES = MODES
    predict_all = staticmethod(predict_all)


def run(work: Path, *, start: int, count: int, dimension: int, workers: int) -> None:
    """Run one all-emitter training ablation and write paired field scores.

    Parameters
    ----------
    work : Path
        Empty output directory for weights and the report.
    start, count : int
        First IC and number of ICs. Use 120 and 12 for the development panel.
    dimension : int
        Grids per side, 8, 16 or 32.
    workers : int
        Parallel workers used for small-box input generation.
    """
    if not 1 <= workers <= 8 or dimension not in (8, 16, 32):
        raise ValueError("Invalid weight study configuration")
    train, keys = control._activation_pairs(start, count)
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("Select an empty study directory")
    build = partial(control._case, dimension=dimension, encoder=_AllEmitters)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        head = fit([(s, c[3]) for s, c in pool.map(build, train)])
        _save(work / "sweep.json", head)
        control._panel(
            work / f"weights_{start}",
            head,
            train,
            keys,
            list(pool.map(build, keys)),
            readout=_Readout,
            schema="synthetic-activation-weights-v1",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--dimension", type=int, choices=(8, 16, 32), default=16)
    parser.add_argument("--workers", type=int, default=2)
    run(**vars(parser.parse_args()))
