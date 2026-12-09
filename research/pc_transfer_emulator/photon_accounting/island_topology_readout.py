"""Continuous local topology correction on a frozen native CNN's neutral fraction."""

import argparse
import json
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.ndimage import gaussian_filter
from .angular_mask_geometry import _periodic_labels
from . import island_distilled_emulator as parent_model
from scipy.special import expit, logit

from research.pc_analytic_emulator.late_candidate import local_bound
from .island_front_model import _capped_odds


def _gradient(field):
    return [0.5 * (np.roll(field, 1, k) - np.roll(field, -1, k)) for k in range(3)]


def _features(source, capacity, prior, redshift, box_len):
    dt = np.float32
    density = (capacity / capacity.mean()).astype(dt)
    emitter = (source / capacity.mean()).astype(dt)
    upper = local_bound(source, capacity, redshift, box_len)
    ratio = np.divide(prior, upper, out=np.zeros_like(prior), where=upper > 0)
    logits = logit(np.clip(ratio, 1.0e-8, 1.0 - 1.0e-8))
    base = np.asarray(prior, dtype=dt)
    donor = np.maximum(emitter - density * (1.0 - upper).astype(dt), 0.0)
    vacant = density * base
    out = [
        base,
        np.tanh(logits / 6).astype(dt),
        upper.astype(dt),
        np.log(density),
        np.log1p(emitter),
        np.log1p(donor),
    ]

    def shift(a, offset):
        return np.roll(a, offset, axis=(0, 1, 2))

    groups = []
    for norm in (1, 2, 3):
        groups.append(
            [
                d
                for d in product((-1, 0, 1), repeat=3)
                if sum(v * v for v in d) == norm and next(v for v in d if v) > 0
            ]
        )
    # A removed throat and a genuine neutral ridge have different opposing-neighbour
    # patterns. Store invariant pairwise extrema and soft counts, including corners.
    for offsets in groups:
        pairs = []
        anti = []
        covered = []
        for d in offsets:
            l, r = (shift(base, tuple(sign * v for v in d)) for sign in (-1, 1))
            pairs.append(np.minimum(l, r))
            anti.append(np.maximum(l, r))
            covered.append(expit((l - 0.9) / 0.05) + expit((r - 0.9) / 0.05))
        out.extend(
            (
                np.mean(pairs, axis=0),
                np.maximum.reduce(pairs),
                np.minimum.reduce(pairs),
                np.mean(anti, axis=0),
                np.mean(covered, axis=0),
            )
        )
    # Fixed near/far convolutions measure asymmetric external illumination relative
    # to intervening predicted neutral density. No propagated radiation enters these stencils.
    source_widths = [
        donor,
        gaussian_filter(donor, 0.85, mode="wrap"),
        gaussian_filter(donor, 1.5, mode="wrap"),
    ]
    neutral_widths = [vacant, gaussian_filter(vacant, 0.85, mode="wrap")]
    for level, k in enumerate((1, 2)):
        for offsets in groups:
            light = []
            shadow = []
            contrasts = []
            align = []
            for d in offsets:
                pairlight = []
                for sign in (-1, 1):
                    dn = tuple(sign * k * v for v in d)
                    df = tuple(u * 2 for u in dn)
                    close = shift(source_widths[level], dn)
                    far = shift(source_widths[level + 1], df)
                    col = shift(neutral_widths[level], dn)
                    illumination = (far + 0.25 * close) / (1.0 + 3.0 * col)
                    pairlight.append(illumination)
                    light.append(np.log1p(illumination))
                    shadow.append(np.log1p(far) * col)
                contrasts.append(
                    np.log1p(np.maximum(*pairlight)) - np.log1p(np.minimum(*pairlight))
                )
                align.append(np.minimum(*pairlight))
            out.extend(
                (
                    np.mean(light, axis=0),
                    np.maximum.reduce(light),
                    np.mean(shadow, axis=0),
                    np.mean(contrasts, axis=0),
                    np.mean(align, axis=0),
                )
            )
    for sig in (0.65, 1.2, 2.3):
        sm = gaussian_filter(base, sig, mode="wrap")
        ds = gaussian_filter(donor, sig, mode="wrap")
        u, v = _gradient(sm), _gradient(ds)
        out.extend(
            (
                sm,
                sm - base,
                np.log1p(ds),
                sum(i * i for i in u),
                sum(i * j for i, j in zip(u, v)),
            )
        )
    x = np.stack(out, axis=-1).astype(dt, copy=False)
    return x.reshape(-1, x.shape[-1]), upper, logits


def _basis(x, m):
    mean = np.asarray(m["mu"], np.float32)
    scale = np.asarray(m["sd"], np.float32)
    std = np.clip((x - mean) / scale, -8.0, 8.0)
    h = np.tanh(
        std @ np.asarray(m["projection"], np.float32)
        + np.asarray(m["bias"], np.float32)
    )
    return np.column_stack([np.ones(len(x), np.float32), std, h])


def _fit_coefficients(samples):
    """Fit a smooth log-odds residual with locally increased loss around xHI=0.9."""
    (
        feature_rows,
        upper_rows,
        logit_rows,
        truth_rows,
        weight_rows,
        island_weight_rows,
    ) = [], [], [], [], [], []
    sampling = np.random.default_rng(529037)
    for s, c, prior, y, z, box in samples:
        x, u, l = _features(s, c, prior, z, box)
        active = np.flatnonzero(u.ravel() > 0.015)
        if len(active) > 8192:
            active = np.sort(sampling.choice(active, 8192, replace=False))
        if not len(active):
            continue
        core_mask = (y > 0.9).astype(np.float32)
        faces = sum(np.roll(core_mask, i, k) for k in range(3) for i in (-1, 1))
        frontier = (faces > 0) & (faces < 6)
        w = (1.0 + 2.0 * frontier * np.exp(-(((y - 0.9) / 0.15) ** 2))).ravel()
        labels = _periodic_labels(core_mask.astype(bool))
        size = np.bincount(labels.ravel(), minlength=1)
        small = (labels > 0) & (size[labels] <= 7)
        weight_inside = 1.0 / np.sqrt(np.maximum(size[labels], 1))
        core = np.where(small, weight_inside, 0.0)
        exterior = np.maximum.reduce(
            [np.roll(core, i, k) for i in (-1, 1) for k in range(3)]
        )
        # Each small reference island and its six-connected neighbours contribute to
        # the threshold loss independently of the large percolating component.
        island_importance = (
            1.0 + 12.0 * core + 5.0 * exterior * ((labels == 0) & (faces > 0))
        )
        island_weight_rows.append(island_importance.ravel()[active])
        feature_rows.append(x[active])
        upper_rows.append(u.ravel()[active])
        logit_rows.append(l.ravel()[active])
        truth_rows.append(y.ravel()[active])
        weight_rows.append(w[active])
    if not feature_rows:
        raise ValueError(
            "No cells with nonzero neutral capacity remain for calibration"
        )
    x = np.concatenate(feature_rows)
    u, l, y, w = map(np.concatenate, (upper_rows, logit_rows, truth_rows, weight_rows))
    object_weights = np.concatenate(island_weight_rows)
    if len(x) > 200000:
        indices = np.sort(sampling.choice(len(x), 200000, replace=False))
        x, u, l, y, w, object_weights = (
            a[indices] for a in (x, u, l, y, w, object_weights)
        )
    dim = x.shape[1]
    rng = np.random.default_rng(581251)
    m = {
        "schema": "topology-readout-v1",
        "mu": x.mean(0, dtype=np.float64).tolist(),
        "sd": np.maximum(x.std(0, dtype=np.float64), 0.06).tolist(),
        "projection": (rng.normal(size=(dim, 144)) * (1.3 / np.sqrt(dim))).tolist(),
        "bias": rng.uniform(-1.0, 1.0, 144).tolist(),
    }
    basis = _basis(x, m).astype(np.float64)
    coeff = np.zeros(basis.shape[1])
    # Local Gauss-Newton approximation for robust xHI and calibrated threshold losses.
    # An independent scalar projection in predict preserves the parent inventory.
    for _ in range(5):
        p = expit(l + np.clip(basis @ coeff, -4, 4))
        value = u * p
        d = u * p * (1 - p)
        err = value - y
        # pseudo-Huber error and soft target around the island boundary
        prob = expit((value - 0.9) / 0.035)
        truth = expit((y - 0.9) / 0.035)
        weight = w / np.sqrt(1.0 + (err / 0.05) ** 2)
        grad = weight * err + 0.016 * object_weights * (prob - truth)
        curvature = weight + 0.016 * object_weights * prob * (1 - prob) / 0.035
        ridge = 0.8
        a = basis.T @ ((d * d * curvature)[:, None] * basis) + ridge * np.eye(
            len(coeff)
        )
        b = -basis.T @ (d * grad) - ridge * coeff
        delta = np.linalg.solve(a, b)
        coeff += 0.8 * delta
    m["coef"] = coeff.tolist()
    return m


def correct(model, s, c, prior, *, redshift, box_len):
    """Redistribute the fitted parent's neutral mass using only current native fields."""
    if model.get("schema") != "topology-readout-v1":
        raise ValueError("Unsupported neutral topology coefficients")
    if prior.max() == 0.0 or prior.min() == 1.0:
        return prior.copy()
    x, u, l = _features(s, c, prior, redshift, box_len)
    coef = np.asarray(model["coef"], np.float32)
    residual = np.empty(len(x), np.float32)
    for start in range(0, len(x), 65536):
        batch = x[start : start + 65536]
        residual[start : start + len(batch)] = _basis(batch, model) @ coef
    return _capped_odds(
        l + np.clip(residual.reshape(c.shape), -4, 4),
        u,
        c,
        float(np.average(prior, weights=c)),
    )


_SCHEMA = "native-island-topology-emulator-v1"


def _parent_seeds(parent):
    groups = (
        parent.get("field", {}).get("training_seeds"),
        parent.get("inventory", {}).get("training_seeds"),
    )
    if any(not group for group in groups):
        raise ValueError("Both parent heads must identify their training seeds")
    return set.union(*(set(map(int, group)) for group in groups))


def package_model(parent, head, training_seeds):
    """Bind a fitted residual readout to the frozen predictor used to construct its features."""
    parent_model._verify(parent)
    seeds = sorted(set(map(int, training_seeds)))
    if not seeds or set(seeds) & _parent_seeds(parent):
        raise ValueError(
            "Residual calibration seeds must be disjoint from both parent fits"
        )
    if head.get("schema") != "topology-readout-v1":
        raise ValueError("Unsupported topology coefficients")
    payload = {
        "schema": _SCHEMA,
        "parent": parent,
        "head": head,
        "training_seeds": seeds,
    }
    return {**payload, "sha256": parent_model._digest(payload)}


def fit(parent, samples):
    """Fit on co-registered *disjoint training seeds* while freezing both parent heads.

    Samples use the validated manifest format defined by island_distilled_data.
    All nominal fields from a new calibration seed may be used. The source
    multiplier estimates the training exposure for a saved finite-dose prefix.
    """
    parent_model._verify(parent)
    seen = set()
    forbidden = _parent_seeds(parent)

    def training_fields():
        for row in samples:
            seed = int(row["seed"])
            if seed in forbidden:
                raise ValueError(
                    f"Residual training seed {seed} was used to fit the parent"
                )
            s, c, y = (np.asarray(row[k], dtype=np.float64) for k in ("s", "c", "xhi"))
            if (
                y.shape != c.shape
                or not np.isfinite(y).all()
                or np.any((y < 0) | (y > 1))
            ):
                raise ValueError("Invalid neutral-fraction calibration target")
            z, box, periods = (
                float(row["redshift"]),
                float(row["box_len"]),
                int(row["periods"]),
            )
            p, _ = parent_model.predict(
                parent, s, c, redshift=z, box_len=box, periods=periods
            )
            seen.add(seed)
            yield s, c, p, y, z, box

    return package_model(parent, _fit_coefficients(training_fields()), seen)


def predict(model, s, c, *, redshift, box_len, periods=8):
    """Forecast using a one-file fitted model and return an independent photon ledger."""
    if model.get("schema") != _SCHEMA:
        raise ValueError("Unsupported topology emulator checkpoint")
    s, c = np.asarray(s, dtype=np.float64), np.asarray(c, dtype=np.float64)
    base, audit = parent_model.predict(
        model["parent"], s, c, redshift=redshift, box_len=box_len, periods=periods
    )
    field = correct(model["head"], s, c, base, redshift=redshift, box_len=box_len)
    emitted = s.sum(dtype=np.longdouble)
    atoms = c.sum(dtype=np.longdouble)
    neutral = (field * c).sum(dtype=np.longdouble)
    absorbed = ((1 - field) * c).sum(dtype=np.longdouble)
    residual = abs(emitted - absorbed - audit["predicted_unabsorbed"]) / (
        emitted if emitted else atoms
    )
    if abs(neutral / atoms - audit["mass_xhi"]) > 1e-10:
        raise RuntimeError("Topology correction changed the assigned neutral mass")
    return field, {
        **audit,
        "model_sha256": model["sha256"],
        "parent_sha256": model["parent"]["sha256"],
        "field_name": "topology_readout",
        "predicted_absorbed": float(absorbed),
        "relative_photon_residual": float(residual),
        "mass_xhi": float(neutral / atoms),
        "volume_xhi": float(field.mean()),
    }


def _verify(model):
    if model.get("schema") != _SCHEMA or model.get("sha256") != parent_model._digest(
        {k: v for k, v in model.items() if k != "sha256"}
    ):
        raise ValueError("Topology emulator checkpoint checksum differs")
    parent_model._verify(model["parent"])


def save(path, model):
    _verify(model)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(model, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
    Path(f.name).replace(path)


def load(path):
    model = json.loads(Path(path).read_text())
    _verify(model)
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    training = commands.add_parser(
        "fit",
        help="Fit the readout using labelled seeds disjoint from both parent fits",
    )
    training.add_argument(
        "--model", type=Path, required=True, help="Frozen native-input parent JSON"
    )
    training.add_argument(
        "--calibration", type=Path, nargs="+", required=True, help="Training manifests"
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
            [args.model, *args.calibration]
            if args.action == "fit"
            else [args.model, args.input]
        )
    }:
        parser.error("Output must be distinct from all input files")
    if args.action == "fit":
        from .island_distilled_data import iter_training

        def samples():
            for path in args.calibration:
                yield from iter_training(path)

        save(args.output, fit(parent_model.load(args.model), samples()))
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
