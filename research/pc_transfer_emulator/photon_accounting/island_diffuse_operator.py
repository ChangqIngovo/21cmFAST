"""Learn a bounded neutral-field residual from screened flux and source-size-dependent kernels."""

import argparse
import json
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter
from scipy.special import expit, logit

from research.pc_analytic_emulator.late_candidate import local_bound

from . import island_distilled_emulator as parent_model
from .island_front_model import _capped_odds

_SCHEMA = "native-screened-spatial-emulator-v1"


@lru_cache(maxsize=64)
def _kernel(n, scale, kind):
    """Fourier coefficients of a radial periodic profile or screened flux kernel."""
    # Cell-volume quadrature of a radial flux kernel. The emitting cell is
    # accounted for by the local photon bound.
    xyz = np.meshgrid(
        *(fft.fftfreq(n) * n for _ in range(3)), indexing="ij", sparse=True
    )
    r2 = sum(d * d for d in xyz)
    r = np.sqrt(r2)
    if kind == "profile":
        grid = expit((1.0 - r / scale) * 5.0) / (1 + (r / max(0.75, scale)) ** 2)
    elif kind == "flux":
        grid = np.exp(-r / scale) / (0.22 + r2)
    else:
        raise ValueError("Unknown screened kernel")
    grid[0, 0, 0] = 0
    grid /= grid.sum()
    return fft.rfftn(grid.astype(np.float32))


def _conv_fft(f, k, n):
    return fft.irfftn(f * k, s=(n,) * 3).astype(np.float32, copy=False)


def _grad(f):
    return [(np.roll(f, -1, k) - np.roll(f, 1, k)) * 0.5 for k in range(3)]


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _stencil(q):
    s = np.zeros_like(q)
    for k in range(3):
        s += np.roll(q, 1, k) + np.roll(q, -1, k)
    return s


def _moments(s, c, prior, z, box, periods):
    """Calculate native source-size, transmission and gas/flux moment channels."""
    norm = c.mean()
    source, density = (np.ascontiguousarray(v / norm, dtype=np.float32) for v in (s, c))
    n = len(c)
    upper = local_bound(s, c, z, box)
    cap = upper.astype(np.float32)
    base = prior.astype(np.float32)
    logbase = logit(
        np.clip(
            np.divide(base, cap, out=np.zeros_like(base), where=cap > 0), 0.0002, 0.9998
        )
    )
    donors = np.maximum(source - (1.0 - cap) * density, 0.0)
    vacant = (density * cap).astype(np.float32)
    rem = base * density
    emission = float(source.mean())
    out = []

    def add(a):
        out.append(np.broadcast_to(np.asarray(a, dtype=np.float32), base.shape))

    def positive(a):
        add(np.log1p(np.maximum(a, 0.0)))

    add(base)
    add(cap)
    add(logbase * 0.2)
    add(np.log(density))
    positive(source)
    positive(donors)
    add(emission)
    add(np.log1p(periods))
    add(np.log((1 + z) / 7.5))
    add(np.log(box / n / 2.0))
    # Strömgren-volume kernels are conditioned on individual donor strengths.
    # Summing first would erase the distinction between one bright source and
    # several fainter sources with the same total luminosity.
    fs = []
    volume = donors / np.maximum(0.15, gaussian_filter(density, 1.2, mode="wrap"))
    radius = (3.0 / (4 * np.pi) * volume) ** (1 / 3)
    centres = np.array([0.45, 0.8, 1.3, 2.1, 3.4, 5.5, 8.9])
    bucket = np.clip(
        np.interp(radius, centres, np.arange(len(centres))), 0, len(centres) - 1
    )
    for i, scale in enumerate(centres):
        f = fft.rfftn(donors * np.maximum(0.0, 1.0 - np.abs(bucket - i)))
        a = _conv_fft(f, _kernel(n, scale, "profile"), n)
        b = _conv_fft(f, _kernel(n, scale * 1.75, "profile"), n)
        fs.append(np.maximum(a, 0))
        positive(a)
        positive(b)
    kernel_flux = sum(fs)
    positive(kernel_flux)
    source_fft = fft.rfftn(donors)
    # Fixed-depth screened-diffusion layers. A large prior neutral column
    # blocks a face; incident flux is larger in cells connected to bright
    # donors through low-opacity neighbours.
    for mfp, strength in ((1.0, 0.5), (2.5, 1.5), (5.0, 4.0)):
        incident = np.maximum(0.0, _conv_fft(source_fft, _kernel(n, mfp, "flux"), n))
        clear = np.exp(
            -np.minimum(16.0, strength * (0.57 * rem + 0.43 * vacant))
        ).astype(np.float32)
        field = incident.copy()
        for layer in range(8):
            # The six-point stencil is a normalized fixed Jacobi update for
            # a screened grid operator with a spatially varying reaction rate.
            avg = _stencil(clear * field) / 6.0
            field = 0.32 * incident + 0.68 * avg * clear
            if layer in (1, 3, 7):
                positive(field)
        positive(incident)
        positive((incident + 0.02) / (field + 0.02))
        add(np.log((field + 0.02) / (density + 0.02)))
    for rad in (0.8, 1.8, 3.8):
        large = gaussian_filter(base, rad, mode="wrap")
        local = gaussian_filter(donors, rad, mode="wrap")
        medium = gaussian_filter(vacant, rad, mode="wrap")
        near = gaussian_filter(rem, rad, mode="wrap")
        grads = [_grad(a) for a in [np.log(local + 0.03), np.log(medium + 0.03), large]]
        add(large)
        add(base - large)
        positive(local)
        positive(near)
        for i, j in [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)]:
            add(np.arcsinh(rad**2 * _dot(grads[i], grads[j])))
        # The angular anisotropy of the donor and remaining-atom fields
        # is encoded by contractions of their trace-free Hessians.
        h1, h2 = [[_grad(g) for g in a] for a in [grads[0], grads[2]]]
        tr = [sum(h[i][i] for i in range(3)) / 3 for h in (h1, h2)]
        for a, b, t1, t2 in [
            (h1, h1, tr[0], tr[0]),
            (h1, h2, tr[0], tr[1]),
            (h2, h2, tr[1], tr[1]),
        ]:
            contraction = sum(
                (a[i][j] - (t1 if i == j else 0)) * (b[i][j] - (t2 if i == j else 0))
                for i in range(3)
                for j in range(3)
            )
            add(np.arcsinh((rad**4) * contraction))
        for a, t, vector in [(h1, tr[0], grads[2]), (h2, tr[1], grads[0])]:
            contraction = sum(
                (a[i][j] - (t if i == j else 0)) * vector[i] * vector[j]
                for i in range(3)
                for j in range(3)
            )
            add(np.arcsinh(rad**3 * contraction))
    return np.stack(out, axis=-1).reshape(c.size, -1), upper, logbase


def _basis(x, m):
    u = np.clip(
        (x - np.array(m["mu"], np.float32)) / np.array(m["sd"], np.float32), -6, 6
    )
    return np.column_stack(
        (
            np.ones(len(x), np.float32),
            u,
            np.tanh(u @ np.array(m["w"], np.float32) + np.array(m["b"], np.float32)),
        )
    )


def correct(model, s, c, prior, *, redshift, box_len, periods=8):
    """Return the corrected field subject to the parent neutral-mass and local bounds."""
    if model.get("schema") != "screened-moment-residual-v1":
        raise ValueError("Unsupported screened feature coefficients")
    if prior.max() <= 0.0 or prior.min() >= 1.0:
        return prior.copy()
    x, u, prior_logits = _moments(s, c, prior, redshift, box_len, periods)
    w = np.asarray(model["coef"], np.float32)
    corr = np.empty(s.size, np.float32)
    for offset in range(0, len(x), 32768):
        stop = offset + 32768
        corr[offset:stop] = np.clip(_basis(x[offset:stop], model) @ w, -8, 8)
    return _capped_odds(
        prior_logits.astype(np.float64) + corr.reshape(s.shape),
        u,
        c,
        float(np.average(prior, weights=c)),
    )


def package_model(parent: dict, head: dict) -> dict:
    """Bind a calibrated spatial residual to the frozen native CNN and inventory."""
    parent_model._verify(parent)
    if head.get("schema") != "screened-moment-residual-v1" or not head.get("seeds"):
        raise ValueError("Expected a fitted screened spatial head")
    payload = {"schema": _SCHEMA, "parent": parent, "head": head}
    return {**payload, "sha256": parent_model._digest(payload)}


def fit(parent: dict, calibration, *, spectral_cases, training_seeds=None) -> dict:
    """Fit a two-objective readout from native training samples without changing the parent.

    Supply separate iterators of dictionaries with seed, s, c, xhi, redshift,
    box_len and periods. Both iterators can describe the same training pool.
    Large fields use deterministic 16-cell crops of full-box features during
    spectral fitting. The returned model forecasts full boxes.
    """
    from . import island_diffuse_fit

    parent_model._verify(parent)
    head = island_diffuse_fit.train(parent, calibration, spectral_cases, training_seeds)
    return package_model(parent, head)


def predict(model, s, c, *, redshift, box_len, periods=8):
    """Forecast using a one-file fitted model and return an independent photon ledger."""
    if model.get("schema") != _SCHEMA:
        raise ValueError("Unsupported topology emulator checkpoint")
    s, c = np.asarray(s, dtype=np.float64), np.asarray(c, dtype=np.float64)
    base, audit = parent_model.predict(
        model["parent"], s, c, redshift=redshift, box_len=box_len, periods=periods
    )
    field = correct(
        model["head"], s, c, base, redshift=redshift, box_len=box_len, periods=periods
    )
    emitted = s.sum(dtype=np.longdouble)
    atoms = c.sum(dtype=np.longdouble)
    neutral = (field * c).sum(dtype=np.longdouble)
    absorbed = ((1 - field) * c).sum(dtype=np.longdouble)
    residual = abs(emitted - absorbed - audit["predicted_unabsorbed"]) / (
        emitted if emitted else atoms
    )
    if abs(neutral / atoms - audit["mass_xhi"]) > 1e-10:
        raise RuntimeError("Screened correction changed the assigned neutral mass")
    return field, {
        **audit,
        "model_sha256": model["sha256"],
        "parent_sha256": model["parent"]["sha256"],
        "field_name": "screened_moment",
        "predicted_absorbed": float(absorbed),
        "relative_photon_residual": float(residual),
        "mass_xhi": float(neutral / atoms),
        "volume_xhi": float(field.mean()),
    }


def _verify(model):
    if model.get("schema") != _SCHEMA or model.get("sha256") != parent_model._digest(
        {k: v for k, v in model.items() if k != "sha256"}
    ):
        raise ValueError("Screened emulator checkpoint checksum differs")
    parent_model._verify(model["parent"])


def save(path, model):
    """Atomically write a verified self-contained screened emulator."""
    _verify(model)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(model, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
    Path(f.name).replace(path)


def load(path):
    """Read and verify the complete native-inference checkpoint."""
    model = json.loads(Path(path).read_text())
    _verify(model)
    return model


def main(argv=None):
    """Fit a screened residual or forecast native input arrays."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    training = commands.add_parser(
        "fit",
        help="Fit the spatial residual and spectral loss on native training pairs",
    )
    training.add_argument(
        "--model", type=Path, required=True, help="Frozen native-input parent JSON"
    )
    training.add_argument(
        "--calibration", type=Path, nargs="+", required=True, help="Training manifests"
    )
    training.add_argument(
        "--spectral-calibration",
        type=Path,
        nargs="+",
        help="Optional training manifests for the separate full-field spectral loss",
    )
    training.add_argument(
        "--output", type=Path, required=True, help="Complete fitted emulator JSON"
    )
    prediction = commands.add_parser(
        "predict", help="Forecast from a self-contained calibrated checkpoint"
    )
    prediction.add_argument("--model", type=Path, required=True)
    prediction.add_argument("--input", type=Path, required=True)
    prediction.add_argument("--output", type=Path, required=True)
    prediction.add_argument("--redshift", type=float, required=True)
    prediction.add_argument("--box-len", type=float, required=True)
    prediction.add_argument("--periods", type=int, default=8)
    args = parser.parse_args(argv)
    if args.output.resolve() in {
        p.resolve()
        for p in (
            [args.model, *args.calibration, *(args.spectral_calibration or [])]
            if args.action == "fit"
            else [args.model, args.input]
        )
    }:
        parser.error("Output must be distinct from all input files")
    if args.action == "fit":
        from .island_distilled_data import iter_training

        def samples(paths):
            for path in paths:
                yield from iter_training(path)

        save(
            args.output,
            fit(
                parent_model.load(args.model),
                samples(args.calibration),
                spectral_cases=samples(args.spectral_calibration or args.calibration),
            ),
        )
        return
    with np.load(args.input, allow_pickle=False) as data:
        keys = next(
            (
                pair
                for pair in (("s", "c"), ("source", "capacity"))
                if set(pair) <= set(data.files)
            ),
            None,
        )
        if keys is None:
            parser.error("Expected a native NPZ with s,c or source,capacity")
        field, info = predict(
            load(args.model),
            data[keys[0]],
            data[keys[1]],
            redshift=args.redshift,
            box_len=args.box_len,
            periods=args.periods,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as f:
        np.savez(f, xHI=field, diagnostics=json.dumps(info, allow_nan=False))
    Path(f.name).replace(args.output)


if __name__ == "__main__":
    main()
