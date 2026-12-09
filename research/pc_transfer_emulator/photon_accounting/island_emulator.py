"""Continuous neutral-island corrections to the frozen native angular-dose emulator."""

import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from research.pc_analytic_emulator.late_campaign.island_runtime.residual_model import (
    _draw,
)
from research.pc_analytic_emulator.late_campaign.neural_runtime.projection import (
    project,
)
from research.pc_analytic_emulator.late_candidate import local_bound
from research.pc_analytic_emulator.late_validation import LEDGER_TOL
from research.pc_transfer_emulator.dose_network import network
from research.pc_transfer_emulator.transport import _inventory
from research.pc_transfer_emulator.validated.run import archive

from .angular_mask_geometry import _periodic_labels
from .island_score import _links
from .pretraining_audit import SPLITS

VARIANTS = ("frozen", "uniform", "island_weighted", "small_island_weighted")
FROZEN_SHA256 = "e257b8a5f67cfc0d86595a64b218b46de8b05cad0c998d61f8e92b9c60cb5e49"
_SCHEMA = "finite-angular-island-residual-v1"
_BLOCK = 65536


def frozen(
    source: np.ndarray,
    capacity: np.ndarray,
    *,
    redshift: float = 6.5,
    box_len: float = 256.0,
    threads: int = 1,
) -> tuple[np.ndarray, float]:
    """Evaluate the fixed dose network from the two native fields.

    Parameters
    ----------
    source, capacity : ndarray
        Escaped source photons and hydrogen atoms per cell.
    redshift, box_len : float
        Coeval redshift and comoving periodic side length in Mpc.
    threads : int
        OpenMP threads for the native dose encoder.

    Returns
    -------
    field, reserve : ndarray, float
        Neutral fraction and independently predicted unabsorbed photon count.
    """
    raw = Path(network.__file__).with_name("l64_model.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN_SHA256:
        raise ValueError("Frozen dose-network weights differ from the released model")
    return network.predict(
        json.loads(raw), source, capacity, redshift, box=box_len, threads=threads
    )


def _field(a: np.ndarray, shape: tuple) -> np.ndarray:
    field = np.asarray(a, dtype=np.float64)
    if (
        field.shape != shape
        or not np.all(np.isfinite(field))
        or field.min() < 0
        or field.max() > 1
    ):
        raise ValueError("Expected aligned, bounded, finite neutral fractions")
    return field


def _audit(s: np.ndarray, c: np.ndarray, field: np.ndarray, reserve: float) -> dict:
    emitted = np.sum(s, dtype=np.longdouble)
    absorbed = np.sum(c * (1.0 - field), dtype=np.longdouble)
    residual = abs(emitted - absorbed - reserve)
    if not np.isfinite(reserve) or reserve < 0 or residual > LEDGER_TOL * emitted:
        raise ValueError(
            "Delivered field disagrees with the independently predicted photon budget"
        )
    return {
        "emitted": float(emitted),
        "absorbed": float(absorbed),
        "predicted_unabsorbed": float(reserve),
        "relative_photon_residual": float(residual / emitted) if emitted else 0.0,
    }


def _budget_terms(
    s: np.ndarray, c: np.ndarray, p: np.ndarray, upper: np.ndarray
) -> tuple:
    atoms, photons, floor, ceiling = _inventory(c, s, upper)
    q = float(np.average(p, weights=c))
    room = float(ceiling - floor)
    donor = (
        float(np.sum(np.maximum(s - c, 0.0), dtype=np.longdouble) / photons)
        if photons
        else 0.0
    )
    fraction = float(np.clip((q - floor) / room, 0.0, 1.0)) if room > 1e-12 else 0.0
    return atoms, photons, q, floor, ceiling, np.array([1.0, fraction, donor])


def _features(p: np.ndarray, s: np.ndarray, c: np.ndarray, upper: np.ndarray) -> tuple:
    surplus = np.maximum(s - c, 0.0)
    columns = [
        2 * p - 1,
        2 * upper - 1,
        np.tanh(np.log(c / c.mean())),
        np.tanh(np.log1p(s / c)),
    ]
    for sigma in (1.0, 4.0):
        columns.extend(
            (
                2 * gaussian_filter(p, sigma, mode="wrap") - 1,
                np.tanh(np.log1p(gaussian_filter(surplus, sigma, mode="wrap") / c)),
            )
        )
    return tuple(column.ravel() for column in columns)


def _design(
    columns: tuple, ids: np.ndarray | slice, hidden: np.ndarray, bias: np.ndarray
) -> np.ndarray:
    x = np.column_stack([col[ids] for col in columns])
    return np.column_stack((np.ones(len(x)), x, np.tanh(x @ hidden + bias)))


def _ridge(gram: np.ndarray, rhs: np.ndarray, count: int) -> list:
    return np.linalg.solve(gram + 1e-5 * count * np.eye(len(rhs)), rhs).tolist()


def _object_emphasis(
    prior: np.ndarray, ref: np.ndarray, check: np.ndarray
) -> np.ndarray:
    """Weight small stable islands and fully unsupported frozen islands in the training loss."""
    f, c = (_periodic_labels(x > 0.9) for x in (ref, check))
    fs, cs = (np.bincount(a[a > 0], minlength=1) for a in (f, c))
    _, _, stable, _ = _links(f, c, fs, cs)
    # Upweight the intersecting cells of matched teacher islands, never their
    # resolution-dependent extension. Per-cell emphasis falls as 1/sqrt(volume).
    confirmed = np.minimum(8.0, np.sqrt(128.0 / np.maximum(fs, 1))) * stable
    boost = confirmed[f] * (c > 0)
    prior_labels = _periodic_labels(prior > 0.9)
    sizes = np.bincount(prior_labels[prior_labels > 0], minlength=1)
    false_island = sizes > 0
    false_island[prior_labels[(f > 0) | (c > 0)]] = False
    negative = np.minimum(8.0, np.sqrt(128.0 / np.maximum(sizes, 1))) * false_island
    np.maximum(boost, negative[prior_labels], out=boost)
    # One exterior face-neighbour layer receives half the object's emphasis.
    halo = boost.copy()
    for axis in range(3):
        for shift in (-1, 1):
            np.maximum(halo, 0.5 * np.roll(boost, shift, axis), out=halo)
    return halo


def fit(
    samples: Iterable[tuple],
    *,
    redshift: float = 6.5,
    box_len: float = 256.0,
    training_seeds: Iterable[int] | None = None,
) -> dict:
    """Fit three spatial objectives and one shared inventory using training seeds.

    Parameters
    ----------
    samples : iterable
        (seed, source, capacity, frozen xHI, frozen reserve, higher-angle xHI,
        lower-angle xHI) tuples, streamed in native grid order. Both slope arms
        from a realization belong to its prospective seed split.
    redshift, box_len : float
        Redshift and comoving side length of the training coevals.
    training_seeds : iterable of int, optional
        Prespecified training realizations for a separate experiment. Defaults
        to the original prospective campaign.

    Returns
    -------
    dict
        JSON-serializable coefficients, frozen feature provenance and training seeds.
    """
    rng = np.random.default_rng(416)
    allowed = set(SPLITS["train"] if training_seeds is None else training_seeds)
    hidden = rng.normal(0, 1, (8, 32))
    bias = rng.normal(0, 0.6, 32)
    width = 1 + len(hidden) + len(bias)
    grams = np.zeros((len(VARIANTS) - 1, width, width))
    rhs = np.zeros((len(VARIANTS) - 1, width))
    mass_gram, mass_rhs = np.zeros((3, 3)), np.zeros(3)
    seen, count, shape = set(), 0, None
    for seed, source, capacity, base, reserve, ref, check in samples:
        if seed not in allowed:
            raise ValueError(f"{seed} is not a prospective training seed")
        s, c = network._fields(source, capacity, redshift, box_len)
        if shape is not None and shape != c.shape:
            raise ValueError("Mixed training geometry")
        shape = c.shape
        p, ref, check = (_field(x, shape) for x in (base, ref, check))
        _audit(s, c, p, reserve)
        u = local_bound(s, c, redshift, box_len)
        _, _, q, floor, ceiling, features = _budget_terms(s, c, p, u)
        room = float(ceiling - floor)
        if room > 1e-12:
            mass_gram += np.outer(features, features)
            mass_rhs += features * ((np.average(ref, weights=c) - q) / room)
        ids, sample_weights = _draw(np.random.default_rng(int(seed)), p, ref, _BLOCK)
        columns = _features(p, s, c, u)
        design = _design(columns, ids, hidden, bias) * u.ravel()[ids, None]
        delta = (ref - p).ravel()[ids]
        # Smooth emphasis extends from stable neutral interiors to adjacent edges.
        # A false positive from the baseline also receives corrective weight.
        near = gaussian_filter(ref, 1.0, mode="wrap").ravel()[ids]
        focus = np.maximum.reduce((ref.ravel()[ids], p.ravel()[ids], near))
        agreement = 1.0 - np.abs(ref.ravel()[ids] - check.ravel()[ids])
        island_weight = 1 + 3 * agreement * focus
        object_weight = _object_emphasis(p, ref, check).ravel()[ids]
        for j, weights in enumerate(
            (
                sample_weights,
                sample_weights * island_weight,
                sample_weights * (island_weight + agreement * object_weight),
            )
        ):
            weighted_t = design.T * (weights / weights.sum())
            grams[j] += weighted_t @ design
            rhs[j] += weighted_t @ delta
        seen.add(int(seed))
        count += 1
    if not count:
        raise ValueError("Expected training examples")
    return {
        "schema": _SCHEMA,
        "baseline_sha256": FROZEN_SHA256,
        "training_seeds": sorted(seen),
        "training_snapshots": count,
        "box_len": box_len,
        "redshift": redshift,
        "shape": list(shape),
        "hidden": hidden.tolist(),
        "bias": bias.tolist(),
        "budget": _ridge(mass_gram, mass_rhs, count),
        "spatial": {
            name: _ridge(grams[j], rhs[j], count) for j, name in enumerate(VARIANTS[1:])
        },
    }


def predict(
    model: dict,
    variant: str,
    source: np.ndarray,
    capacity: np.ndarray,
    frozen_field: np.ndarray,
    frozen_reserve: float,
    *,
    redshift: float = 6.5,
    box_len: float = 256.0,
) -> tuple[np.ndarray, dict]:
    """Predict a bounded continuous neutral field and audit its photon inventory.

    Parameters
    ----------
    model : dict
        Fitted model bundle from training seeds.
    variant : str
        Frozen parent, uniform residual, neutral-region weighting or small-island weighting.
    source, capacity : ndarray
        Aligned native source and atom counts.
    frozen_field, frozen_reserve : ndarray, float
        Native-only outputs from the released frozen model.
    redshift, box_len : float
        Coeval redshift and comoving box length.

    Returns
    -------
    field, audit : ndarray, dict
        Projected xHI and photon counts. The predicted reserve combines photons
        crossing the tracing boundary and photons left unprocessed by the teacher.
    """
    s, c = network._fields(source, capacity, redshift, box_len)
    p = _field(frozen_field, c.shape)
    audit = _audit(s, c, p, frozen_reserve)
    if variant not in VARIANTS:
        raise ValueError(f"Unknown spatial model {variant}")
    if variant == "frozen":
        return p, audit
    if (
        model["schema"] != _SCHEMA
        or model["baseline_sha256"] != FROZEN_SHA256
        or model["shape"] != list(c.shape)
        or model["redshift"] != redshift
        or model["box_len"] != box_len
    ):
        raise ValueError("Model provenance or geometry differs from training")
    u = local_bound(s, c, redshift, box_len)
    atoms, photons, q, floor, ceiling, features = _budget_terms(s, c, p, u)
    target = np.clip(
        q + float(ceiling - floor) * (features @ model["budget"]), floor, ceiling
    )
    # Reserve is fixed independently of the spatial decoder and its output.
    reserve = float(max(0.0, photons - atoms * (1.0 - target)))
    if floor == target and photons <= atoms:
        reserve = 0.0
    columns = _features(p, s, c, u)
    field = p.copy(order="C")
    hidden, bias = (np.asarray(model[k]) for k in ("hidden", "bias"))
    for start in range(0, field.size, _BLOCK):
        ids = slice(start, start + _BLOCK)
        field.ravel()[ids] += u.ravel()[ids] * (
            _design(columns, ids, hidden, bias) @ model["spatial"][variant]
        )
    field = project(field, c, float(target), u)
    return field, _audit(s, c, field, reserve)


def serve(
    bundle_path: Path, native_path: Path, output: Path, *, threads: int = 1
) -> None:
    """Run a validation-selected model on a new coeval with matching configuration.

    Parameters
    ----------
    bundle_path : Path
        Study model JSON with the fitted coefficients and selected variant.
    native_path : Path
        Native forecast archive containing source photons `s` and atom capacity `c`.
        Its grid and physical configuration must match the training campaign.
    output : Path
        New NPZ file for the continuous neutral fraction and its photon audit.
    threads : int
        OpenMP threads used to compute the frozen dose encoder.
    """
    if output.exists():
        raise FileExistsError(output)
    raw = bundle_path.read_bytes()
    bundle = json.loads(raw)
    model = bundle["model"]
    variant = bundle["selected_variant"]
    if (
        model["schema"] != _SCHEMA
        or model["baseline_sha256"] != FROZEN_SHA256
        or variant not in VARIANTS
    ):
        raise ValueError("Unrecognized neutral-island study bundle")
    with np.load(native_path, allow_pickle=False) as grid:
        s, c = grid["s"], grid["c"]
        for key, expected in (
            ("redshift", model["redshift"]),
            ("box_len", model["box_len"]),
        ):
            if key in grid and float(grid[key]) != expected:
                raise ValueError(f"Native {key} differs from the model bundle")
    if model["shape"] != list(c.shape) or s.shape != c.shape:
        raise ValueError("Native grid geometry differs from the model bundle")
    geometry = {"redshift": model["redshift"], "box_len": model["box_len"]}
    baseline, reserve = frozen(s, c, threads=threads, **geometry)
    field, audit = predict(model, variant, s, c, baseline, reserve, **geometry)
    report = {
        **audit,
        **geometry,
        "variant": variant,
        "study_commit": bundle["commit"],
        "study_bundle_sha256": hashlib.sha256(raw).hexdigest(),
        "source_sha256": hashlib.sha256(np.ascontiguousarray(s)).hexdigest(),
        "capacity_sha256": hashlib.sha256(np.ascontiguousarray(c)).hexdigest(),
        "threads": threads,
    }
    archive(output, xHI=field, audit=json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=serve.__doc__.splitlines()[0])
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--native", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    serve(args.bundle, args.native, args.output, threads=args.threads)
