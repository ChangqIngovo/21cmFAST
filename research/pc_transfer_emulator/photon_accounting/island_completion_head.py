"""Calibrate the end of finite-dose ionization trajectories on training fields."""

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from . import island_distilled_emulator as parent
from . import island_learned_inventory as inventory
from . import island_v3_study as metrics

SCHEMA = "native-completion-envelope-v1"
MAX_CORRECTION = metrics.RESERVE_ATOL_PER_H


def fit(samples: Iterable[dict], *, training_seeds: Iterable[int]) -> dict:
    """Identify a completion bracket supported by every training source morphology.

    Each row has native photon counts `s`, capacity `c`, a 32-dose neutral
    target `xhi`, and the seed, arm, geometry and redshift. All geometries are
    calibrated separately. At least two independent seeds and a resolved and
    completed state for each distinct source are required for extrapolation.
    """
    allowed = set(map(int, training_seeds))
    curves = defaultdict(lambda: defaultdict(list))
    seen = set()
    for r in samples:
        seed = int(r["seed"])
        if seed not in allowed:
            raise ValueError("Calibration includes an unregistered seed")
        if r.get("doses", 32) != 32:
            continue
        s, c, x = (np.asarray(r[name], dtype=np.float64) for name in ("s", "c", "xhi"))
        if (
            s.ndim != 3
            or len(set(s.shape)) != 1
            or s.shape != c.shape
            or x.shape != c.shape
            or not all(np.isfinite(v).all() for v in (s, c, x))
            or np.any(s < 0)
            or np.any(c <= 0)
            or np.any((x < 0) | (x > 1))
        ):
            raise ValueError("Invalid completion training grids")
        # A sparse finite-pulse label stores remaining/c. Rebuild the native
        # 1 - ions/c convention before applying the native one-ion-ULP test.
        # Native calibration targets and every held-out score retain their
        # original representation.
        if str(r.get("fidelity", "native")) == "sparse_finite_pulse":
            x = 1.0 - (c - x * c) / c
        e = float(s.sum(dtype=np.longdouble) / c.sum(dtype=np.longdouble))
        geo = inventory._geometry_key(len(c), r["box_len"], r["redshift"], r["periods"])
        curves[geo][(seed, str(r["arm"]))].append(
            (round(e, 12), metrics._roundoff_ionized(x, c))
        )
        seen.add(seed)
    design = sorted(
        (geo, seed, arm, e, ok)
        for geo, families in curves.items()
        for (seed, arm), curve in families.items()
        for e, ok in curve
    )
    brackets = {}
    for geo, sources in curves.items():
        if len({k[0] for k in sources}) < 2:
            continue
        if any({ok for _, ok in curve} != {True, False} for curve in sources.values()):
            continue
        # No completed row below this bound can certify all training morphologies.
        last_active = max(e for rows in sources.values() for e, ok in rows if not ok)
        earliest = [
            [e for e, ok in rows if ok and e > max(last_active, 1.0)]
            for rows in sources.values()
        ]
        if all(earliest):
            upper = max(min(q) for q in earliest)
            brackets[geo] = {
                "start": max(1.0, last_active),
                "end": upper,
                "seeds": len({k[0] for k in sources}),
            }
    result = {
        "schema": SCHEMA,
        "calibration_fields": len(design),
        "calibration_design_sha256": parent._digest(design),
        "brackets": brackets,
        "training_seeds": sorted(seen),
        "max_correction_per_H": MAX_CORRECTION,
    }
    return {**result, "sha256": parent._digest(result)}


def _smooth(t: float) -> float:
    v = min(1.0, max(0.0, t))
    return v * v * (3.0 - 2.0 * v)


def correct(
    head: dict,
    s: np.ndarray,
    c: np.ndarray,
    xhi: np.ndarray,
    audit: dict,
    *,
    redshift: float,
    box_len: float,
    periods: int = 8,
) -> tuple[np.ndarray, dict]:
    """Return a bounded, continuous completion correction and recompute the emitted-photon ledger."""
    key = inventory._geometry_key(len(c), box_len, redshift, periods)
    bracket = head["brackets"].get(key)
    if bracket is None:
        return xhi, audit
    atoms, emitted = (arr.sum(dtype=np.longdouble) for arr in (c, s))
    e = float(emitted / atoms)
    if e <= bracket["start"]:
        return xhi, audit
    neutral = np.sum(c * xhi, dtype=np.longdouble) / atoms
    cap = head["max_correction_per_H"]
    if neutral > cap or not np.any(xhi):
        return xhi, audit
    # The taper is exactly unity for resolved partial fields and exactly zero
    # above the calibrated endpoint when less than half the allowance remains.
    strength = _smooth((e - bracket["start"]) / (bracket["end"] - bracket["start"]))
    strength *= _smooth(2.0 * (1.0 - float(neutral) / cap))
    if strength == 0:
        return xhi, audit
    corrected = xhi * (1.0 - strength)
    left = np.sum(c * corrected, dtype=np.longdouble)
    free = (emitted - atoms) + left
    ionized = np.sum((1.0 - corrected) * c, dtype=np.longdouble)
    signed = float((emitted - ionized - free) / emitted)
    return corrected, {
        **audit,
        "mass_xhi": float(left / atoms),
        "volume_xhi": float(np.mean(corrected)),
        "predicted_absorbed": float(ionized),
        "predicted_unabsorbed": float(free),
        "unabsorbed_per_H": float(free / atoms),
        "signed_photon_residual": signed,
        "relative_photon_residual": abs(signed),
        "completion_removed_per_H": float(neutral - left / atoms),
    }


def _predictor(model):
    if model.get("schema") == parent._SCHEMA:
        return parent
    from . import island_latent_trajectory

    if model.get("schema") == island_latent_trajectory.SCHEMA:
        return island_latent_trajectory
    raise ValueError("Unsupported native parent model")


def attach(model: dict, head: dict) -> dict:
    """Bind a learned completion envelope to a native CNN or learned exposure trajectory."""
    base = _predictor(model)
    base._verify(model)
    if head.get("schema") != SCHEMA or parent._digest(
        {k: v for k, v in head.items() if k != "sha256"}
    ) != head.get("sha256"):
        raise ValueError("Invalid completion head")
    result = {
        "schema": "native-distilled-completion-v1"
        if base is parent
        else "native-trajectory-completion-v1",
        "parent": model,
        "completion": head,
    }
    return {**result, "sha256": parent._digest(result)}


def predict(
    model: dict,
    s: np.ndarray,
    c: np.ndarray,
    *,
    redshift: float,
    box_len: float,
    periods: int = 8,
) -> tuple[np.ndarray, dict]:
    """Use native fields and the learned completion envelope to forecast neutral hydrogen."""
    kwargs = {"redshift": redshift, "box_len": box_len, "periods": periods}
    x, a = _predictor(model["parent"]).predict(model["parent"], s, c, **kwargs)
    x, a = correct(model["completion"], np.asarray(s), np.asarray(c), x, a, **kwargs)
    return x, {**a, "model_sha256": model["sha256"], "field_name": "completion"}


def load(path: Path | str) -> dict:
    """Read a self-contained model and verify both training receipts."""
    result = json.loads(Path(path).read_text())
    if result != attach(result["parent"], result["completion"]):
        raise ValueError("Invalid wrapped completion checkpoint")
    return result


def save(path: Path | str, model: dict) -> None:
    """Atomically write a self-contained native completion forecast."""
    from research.pc_transfer_emulator.validated.run import write

    if model != attach(model["parent"], model["completion"]):
        raise ValueError("Invalid wrapped completion checkpoint")
    write(Path(path), model)


def _records(paths, fidelity):
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            row = {
                key: f[key].item() if f[key].ndim == 0 else f[key] for key in f.files
            }
        if "xhi" not in row and "stages" in row:
            row["xhi"] = row["xhi_stages"][list(row["stages"]).index(32)]
        yield {**row, "fidelity": fidelity}


def main(argv=None):
    """Fit a signed, geometry-specific envelope and bind it to an existing CNN."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--native", type=Path, nargs="*", default=[])
    parser.add_argument("--sparse", type=Path, nargs="*", default=[])
    args = parser.parse_args(argv)
    if args.output.resolve() in {
        f.resolve() for f in [args.parent, *args.native, *args.sparse]
    }:
        parser.error("Output path belongs to an input")
    from itertools import chain

    rows = chain(
        _records(args.native, "native"), _records(args.sparse, "sparse_finite_pulse")
    )
    head = fit(rows, training_seeds=args.training_seeds)
    if not head["brackets"]:
        parser.error(
            "No registered training geometry brackets completion for every source"
        )
    raw = json.loads(args.parent.read_text())
    save(args.output, attach(raw, head))


if __name__ == "__main__":
    main()
