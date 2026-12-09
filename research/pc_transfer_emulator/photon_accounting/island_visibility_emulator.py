"""Learn a non-local neutral-field residual using static gated periodic convolutions."""

import argparse
import ctypes
import json
import os
import subprocess
from collections.abc import Iterable
from functools import lru_cache
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit, logit

from research.pc_analytic_emulator.late_candidate import local_bound

from . import island_distilled_emulator as native
from .angular_mask_geometry import _periodic_labels
from .island_front_model import _capped_odds

_SCHEMA = "native-gated-convolution-v1"
_GROUPS = (1, 2, 3, 5, 6)
_DIRECTIONS = {
    norm: tuple(
        v
        for v in product(range(-2, 3), repeat=3)
        if sum(z * z for z in v) == norm and next(z for z in v if z) > 0
    )
    for norm in _GROUPS
}


@lru_cache(maxsize=1)
def _compiled_convolution():
    """Compile the optional CPU implementation of the fixed stencil."""
    with TemporaryDirectory(prefix="pc_gated_cnn_") as directory:
        target = Path(directory) / "gated.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-fopenmp",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(target),
            ],
            check=True,
            timeout=120,
        )
        dll = ctypes.CDLL(str(target))
    fun = dll.visibility_convolution
    integer, ptr = ctypes.c_int, ctypes.c_void_p
    fun.argtypes = [integer, integer, ptr, ptr, ptr, ptr, ptr, integer]
    fun.restype = None
    return fun


def _cpu_bank(
    source: np.ndarray,
    gates: np.ndarray,
    prior: np.ndarray,
    offsets: tuple,
    output: np.ndarray,
    threads: int,
) -> None:
    """Compute one orientation-pooled block using the optional compiled kernel."""
    arrays = (
        np.ascontiguousarray(offsets, dtype=np.int32),
        np.ascontiguousarray(source, dtype=np.float32),
        np.ascontiguousarray(gates, dtype=np.float64),
        np.ascontiguousarray(prior, dtype=np.float32),
    )
    if not (output.flags.c_contiguous and output.dtype == np.float32):
        raise ValueError("Expected contiguous CNN feature storage")
    _compiled_convolution()(
        len(prior),
        len(offsets),
        *(a.ctypes.data for a in arrays),
        output.ctypes.data,
        threads,
    )


def _shift(x: np.ndarray, direction: tuple, scale: int = 1) -> np.ndarray:
    return np.roll(x, tuple(scale * d for d in direction), axis=(0, 1, 2))


def _gated_sum(
    values: np.ndarray, gates: np.ndarray, direction: tuple, sign: int
) -> np.ndarray:
    """Sum eight displaced inputs with the intervening multiplicative gates."""
    field, product = values, gates
    for stride in (1, 2, 4):
        field = field + product * _shift(field, direction, sign * stride)
        if stride < 4:
            product = product * _shift(product, direction, sign * stride)
    return _shift(field, direction, sign)


def _context(
    s: np.ndarray, c: np.ndarray, prior: np.ndarray, z: float, box: float, periods: int
) -> tuple:
    """Build cubic-invariant contextual features from finite strided convolutions."""
    upper = local_bound(s, c, z, box)
    ratio = np.divide(prior, upper, out=np.zeros_like(prior), where=upper > 0)
    logits = logit(np.clip(ratio, 1e-8, 1 - 1e-8))
    den = (c / c.mean()).astype(np.float32)
    src = (s / c.mean()).astype(np.float32)
    p = np.asarray(prior, dtype=np.float32)
    u = upper.astype(np.float32)
    donor = np.maximum(src - den * (1 - u), 0)
    energy = float(src.mean())
    # Channels are built one at a time; a 128^3 forecast does not have to
    # retain both a list of entire cubes and a stacked copy.
    bank_size = 10 + 3 * 3 + len(_GROUPS) * 18
    columns = np.empty((bank_size, *p.shape), dtype=np.float32)
    pos = 0

    def add(*grids):
        nonlocal pos
        for grid in grids:
            columns[pos] = grid
            pos += 1

    add(
        p,
        u,
        np.tanh(logits / 6).astype(np.float32),
        np.log(den),
        np.log1p(src),
        np.log1p(donor),
    )
    add(energy, np.log(periods / 8), np.log(len(c) / 16), np.log((1 + z) / 7.5))
    for sigma in (0.7, 1.5, 3.2):
        a = gaussian_filter(donor, sigma, mode="wrap")
        b = gaussian_filter(den * p, sigma, mode="wrap")
        add(np.log1p(a), np.log1p(b), np.log((a + 0.05) / (b + 0.05)))
    source_channel = np.stack((donor, donor, donor, den * p), axis=-1)
    # Positive channels are fixed basis functions. Learned mixtures of short and
    # long kernels allow the response to change with density and residual H I.
    opacity = np.stack(
        (
            0.15 + 0.65 * den * (0.25 + p),
            0.10 + 2.2 * den * (0.07 + p),
            0.10 + 1.4 * den * (0.2 * p + 0.8 * u),
            0.1 + 0.7 * den * (0.12 + p),
        ),
        axis=-1,
    )
    native_threads = int(os.environ.get("PC_VISIBILITY_NATIVE_THREADS", "0"))
    if native_threads < 0:
        raise ValueError("PC_VISIBILITY_NATIVE_THREADS must be non-negative")
    # Keep gates in float64 across NumPy scalar-promotion versions. The
    # symmetry pooling and fitted coefficients use float32.
    opacity = opacity.astype(np.float64)
    for norm in _GROUPS:
        step = np.sqrt(norm)
        attenuation = np.exp(-step * opacity)
        if native_threads:
            _cpu_bank(
                source_channel,
                attenuation,
                p,
                _DIRECTIONS[norm],
                columns[pos : pos + 18],
                native_threads,
            )
            pos += 18
            continue
        accum = np.zeros_like(source_channel)
        square = np.zeros_like(source_channel)
        maximum = np.zeros_like(source_channel)
        opposing = np.zeros_like(source_channel)
        cross = np.zeros_like(p)
        near = np.zeros_like(p)
        for d in _DIRECTIONS[norm]:
            sides = []
            for sign in (1, -1):
                f = np.log1p(_gated_sum(source_channel, attenuation, d, sign))
                accum += f
                square += f * f
                maximum = np.maximum(maximum, f)
                sides.append(f)
            opposing += np.minimum(sides[0], sides[1])
            cross += np.abs(sides[0][..., 1] - sides[1][..., 1]) * np.abs(
                sides[0][..., 3] - sides[1][..., 3]
            )
            near += np.minimum(_shift(p, d), _shift(p, d, -1))
        count = len(_DIRECTIONS[norm])
        avg = accum / (2 * count)
        for bank in (
            avg,
            np.sqrt(np.maximum(square / (2 * count) - avg * avg, 0)),
            maximum,
            opposing / count,
        ):
            add(*(bank[..., j] for j in range(bank.shape[-1])))
        add(cross / count, near / count)
    return np.moveaxis(columns, 0, -1), upper, logits


def _basis(x: np.ndarray, coeff: dict) -> np.ndarray:
    norm = np.clip((x - coeff["mu"]) / coeff["sd"], -6, 6).astype(np.float32)
    return np.column_stack(
        (
            norm,
            np.tanh(norm @ coeff["projection"] + coeff["bias"]),
            np.ones(len(x), dtype=np.float32),
        )
    )


def _coefficients(model: dict) -> dict:
    return {
        k: np.asarray(model[k], dtype=np.float32)
        for k in ("mu", "sd", "projection", "bias", "beta")
    }


def correct(
    head: dict,
    source: np.ndarray,
    capacity: np.ndarray,
    prior: np.ndarray,
    *,
    redshift: float,
    box_len: float,
    periods: int = 8,
) -> np.ndarray:
    """Apply a bounded learned spatial reshaping at the original neutral inventory."""
    if prior.max() == 0 or prior.min() == 1:
        return prior.copy()
    features, u, log_odds = _context(
        source, capacity, prior, redshift, box_len, periods
    )
    coeff = _coefficients(head)
    cols = features.reshape(-1, features.shape[-1])
    residual = np.empty(len(cols), dtype=np.float32)
    for lo in range(0, len(cols), 65536):
        hi = min(lo + 65536, len(cols))
        residual[lo:hi] = _basis(cols[lo:hi], coeff) @ coeff["beta"]
    return _capped_odds(
        log_odds + np.clip(residual.reshape(prior.shape), -4.0, 4.0),
        u,
        capacity,
        float(np.average(prior, weights=capacity)),
    )


def _training_rows(samples: Iterable[dict], parent: dict, cap: int = 1200) -> tuple:
    rng = np.random.default_rng(430687)
    rows = []
    seeds = set()
    for r in samples:
        s, c, y = (np.asarray(r[k], dtype=float) for k in ("s", "c", "xhi"))
        if y.shape != c.shape or not np.isfinite(y).all() or ((y < 0) | (y > 1)).any():
            raise ValueError(
                "Calibration target must be a co-registered bounded neutral fraction"
            )
        cfg = {k: r[k] for k in ("redshift", "box_len", "periods")}
        x, _ = native.predict(parent, s, c, **cfg)
        seeds.add(int(r["seed"]))
        if x.max() < 1e-6 or x.min() > 1 - 1e-7:
            continue
        a, u, log_odds = _context(
            s, c, x, cfg["redshift"], cfg["box_len"], cfg["periods"]
        )
        active = np.flatnonzero(
            (u.ravel() > 0.001) & (x.ravel() > 0.00001) & (x.ravel() < 0.99999)
        )
        if len(active) > cap:
            active = np.sort(rng.choice(active, cap, replace=False))
        if not len(active):
            continue
        neutral = y > 0.9
        lab = _periodic_labels(neutral)
        size = np.bincount(lab.ravel())
        small = np.where((lab > 0) & (size[lab] <= 7), 1 / np.sqrt(size[lab]), 0.0)
        around = np.maximum.reduce(
            [np.roll(small, d, axis=ax) for ax in range(3) for d in (-1, 1)]
        )
        weight = 1 + 4 * small + 2 * around
        rows.append(
            (
                a.reshape(-1, a.shape[-1])[active],
                u.ravel()[active],
                log_odds.ravel()[active],
                y.ravel()[active],
                weight.ravel()[active],
            )
        )
    return rows, seeds


def _fit_rows(rows: list) -> dict:
    if not rows:
        raise ValueError("No unsaturated calibration fields")
    x, u, log_odds, y, w = (np.concatenate(v) for v in zip(*rows, strict=True))
    rng = np.random.default_rng(780574)
    if len(x) > 225000:
        sel = np.sort(rng.choice(len(x), 225000, replace=False))
        x, u, log_odds, y, w = (v[sel] for v in (x, u, log_odds, y, w))
    dim = x.shape[-1]
    vals = {
        "mu": np.mean(x, axis=0, dtype=float).astype(np.float32),
        "sd": np.maximum(x.std(0, dtype=float), 0.04).astype(np.float32),
        "projection": rng.normal(0, 1.7 / np.sqrt(dim), (dim, 160)).astype(np.float32),
        "bias": rng.uniform(-1, 1, 160).astype(np.float32),
    }
    a = _basis(x, vals)
    beta = np.zeros(a.shape[1], dtype=np.float64)
    for _ in range(6):
        p = expit(log_odds + np.clip(a @ beta, -4, 4))
        out = u * p
        d = u * p * (1 - p)
        err = out - y
        wt = 1.0 / np.sqrt(1 + (err / 0.06) ** 2)
        phase = expit((out - 0.9) / 0.045)
        fg = expit((y - 0.9) / 0.045)
        grad = wt * err + 0.008 * w * (phase - fg)
        curv = wt + 0.008 * w * phase * (1 - phase) / 0.045
        ridge = 1.35
        hess = np.eye(len(beta)) * ridge
        g = np.zeros(len(beta))
        for start in range(0, len(a), 16384):
            sec = slice(start, start + 16384)
            aa = a[sec].astype(np.float64)
            hess += aa.T @ ((curv[sec] * d[sec] ** 2)[:, None] * aa)
            g += aa.T @ (d[sec] * grad[sec])
        beta -= 0.8 * np.linalg.solve(hess, g + ridge * beta)
    vals["beta"] = beta.astype(np.float32)
    return {k: v.tolist() for k, v in vals.items()}


def fit(parent: dict, samples: Iterable[dict]) -> dict:
    """Fit the spatial correction to co-registered native inputs and labelled training cubes.

    Parameters
    ----------
    parent
        Frozen native-input CNN plus its independently fitted photon inventory.
    samples
        Training dictionaries containing s, c, xhi, seed, redshift, box_len and
        periods. Supply only designated training seeds. Evaluation cubes do not
        enter feature normalization, coefficient fitting or inventory prediction.

    Returns
    -------
    dict
        Self-contained parent and spatial residual parameters with a content digest.
    """
    native._verify(parent)
    rows, seeds = _training_rows(samples, parent)
    payload = {
        "schema": _SCHEMA,
        "parent": parent,
        "head": _fit_rows(rows),
        "training_seeds": sorted(seeds),
    }
    return {**payload, "sha256": native._digest(payload)}


def predict(
    model: dict,
    s: np.ndarray,
    c: np.ndarray,
    *,
    redshift: float,
    box_len: float,
    periods: int = 8,
) -> tuple[np.ndarray, dict]:
    """Predict from two native arrays and a frozen composite checkpoint."""
    if model.get("schema") != _SCHEMA:
        raise ValueError("Incompatible visibility model")
    pred, a = native.predict(
        model["parent"], s, c, redshift=redshift, box_len=box_len, periods=periods
    )
    s, c = np.asarray(s, dtype=float), np.asarray(c, dtype=float)
    x = correct(
        model["head"], s, c, pred, redshift=redshift, box_len=box_len, periods=periods
    )
    em = s.sum(dtype=np.longdouble)
    h = c.sum(dtype=np.longdouble)
    ion = ((1 - x) * c).sum(dtype=np.longdouble)
    return x, {
        **a,
        "relative_photon_residual": float(
            abs(em - ion - a["predicted_unabsorbed"]) / (em if em else h)
        ),
        "mass_xhi": float((x * c).sum(dtype=np.longdouble) / h),
        "volume_xhi": float(x.mean()),
        "predicted_absorbed": float(ion),
        "model_sha256": model["sha256"],
        "field_name": "visibility",
    }


def save(path: Path | str, model: dict) -> None:
    """Persist the composite JSON model with a verified content digest."""
    if native._digest({k: v for k, v in model.items() if k != "sha256"}) != model.get(
        "sha256"
    ):
        raise ValueError("Invalid visibility model digest")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(model, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
    Path(f.name).replace(path)


def load(path: Path | str) -> dict:
    """Load the fitted spatial correction and verify the bound parent parameters."""
    m = json.loads(Path(path).read_text())
    if m.get("schema") != _SCHEMA or native._digest(
        {k: v for k, v in m.items() if k != "sha256"}
    ) != m.get("sha256"):
        raise ValueError("Invalid visibility checkpoint")
    native._verify(m["parent"])
    return m


def main(argv: list[str] | None = None) -> None:
    """Fit the composite from training manifests, or forecast one native input cube."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    training = commands.add_parser(
        "fit", help="Fit spatial weights on labelled training data"
    )
    training.add_argument("--model", type=Path, required=True, help="Frozen native CNN")
    training.add_argument("--calibration", type=Path, nargs="+", required=True)
    training.add_argument("--output", type=Path, required=True)
    prediction = commands.add_parser("predict", help="Predict a native input field")
    prediction.add_argument("--model", type=Path, required=True)
    prediction.add_argument("--input", type=Path, required=True)
    prediction.add_argument("--output", type=Path, required=True)
    prediction.add_argument("--redshift", type=float, required=True)
    prediction.add_argument("--box-len", type=float, required=True)
    prediction.add_argument("--periods", type=int, default=8)
    args = parser.parse_args(argv)
    paths = (
        [args.model, *args.calibration]
        if args.action == "fit"
        else [args.model, args.input]
    )
    if args.output.resolve() in {p.resolve() for p in paths}:
        parser.error("Forecast and training outputs must be separate from inputs")
    if args.action == "fit":
        from .island_distilled_data import iter_training

        samples = (r for p in args.calibration for r in iter_training(p))
        save(args.output, fit(native.load(args.model), samples))
        return
    with np.load(args.input, allow_pickle=False) as source:
        keys = next(
            (
                ks
                for ks in (("s", "c"), ("source", "capacity"))
                if set(ks) <= set(source.files)
            ),
            None,
        )
        if not keys:
            parser.error("Expected an NPZ with s,c or source,capacity")
        x, diag = predict(
            load(args.model),
            source[keys[0]],
            source[keys[1]],
            redshift=args.redshift,
            box_len=args.box_len,
            periods=args.periods,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as f:
        np.savez(f, xHI=x, diagnostics=json.dumps(diag, allow_nan=False))
    Path(f.name).replace(args.output)


if __name__ == "__main__":
    main()
