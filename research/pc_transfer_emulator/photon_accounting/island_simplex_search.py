"""Replay sparse mixtures of already frozen competition forecasts.

The generation-six panels, including both former test panels, are now
development data. A single pass scores all lattice points for both seed
partitions. No mixtures are trained on the omitted seed group. Base model
training and prior model selection are outside this cross-validation.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from research.pc_field_emulator.evaluation import _shell_geometry
from research.pc_transfer_emulator.validated.run import write

from . import island_distilled_score as forecasts
from . import island_score as objects
from . import island_v3_study as audit

_PANELS = (
    "structure",
    "endpoints",
    "blind",
    "epochs",
    "confirmation",
    "prospective_v2",
    "history_v2",
    "response_v3",
    "confirmation_v4",
    "power_v5",
    "spectrum_v6",
    "transfer_v6",
)
_BASELINE = "guard_extended_inverse_tail"
_FOLDS = 6
_SEED = 71216
_UNITS = 8
METRICS = (
    "joint",
    "global_mean",
    "grid",
    "objects",
    "power",
    "reserve",
    "endpoint",
    "primary",
    "fn",
    "fp",
    "matched",
    "false",
    "mass_mae",
    "volume_mae",
    "log_power_cost",
)


def lattice(n, units=_UNITS):
    """Yield all simplex points on up to three distinct models, vertices first."""
    if any(type(i) is not int or i < 1 for i in (n, units)):
        raise ValueError("Positive model and lattice sizes required")
    for k in range(1, min(3, n, units) + 1):
        for group in itertools.combinations(range(n), k):
            for splits in itertools.combinations(range(1, units), k - 1):
                w = np.zeros(n)
                w[list(group)] = np.diff((0, *splits, units)) / units
                yield w


def _gram(x, y, c):
    """Shell power ratio matrices, including all Fourier cross terms."""
    ok, bins, counts, shells, _ = _shell_geometry(len(c), 2.0 * len(c))
    fields = np.concatenate((x, y[None])) * c
    fields -= fields.mean(axis=(1, 2, 3), keepdims=True)
    transformed = np.fft.rfftn(fields, axes=(1, 2, 3))[:, ok]
    values = []
    for k in shells:
        keep = bins == k
        f = transformed[:, keep] * np.sqrt(counts[keep])
        g = (f @ f.conj().T).real
        if g[-1, -1] <= 0:
            return None
        values.append(g[:-1, :-1] / g[-1, -1])
    return np.stack(values)


def _labels(mask):
    labels = objects._periodic_labels(mask)
    return labels, np.bincount(labels[labels > 0], minlength=1)


def _components(x, y, yc, w):
    """Audit each distinct threshold pattern once using periodic connectivity."""
    truth = y > 0.9
    # Keep cells close to ties in the matrix product, even near exact 0.9.
    eps = 8 * np.finfo(float).eps
    uncertain = (x.min(axis=0) <= 0.9 + eps) & (x.max(axis=0) >= 0.9 - eps)
    fixed = x.min(axis=0) > 0.9 + eps
    samples = x[:, uncertain]
    if samples.shape[1]:
        packed = np.packbits(w @ samples > 0.9, axis=1)
        patterns, idx = np.unique(
            packed.view((np.void, packed.shape[1])).ravel(), return_inverse=True
        )
    else:
        patterns = [b""]
        idx = np.zeros(len(w), dtype=int)
    fine, fs = _labels(truth)
    coarse, cs = _labels(yc > 0.9)
    stable = objects._links(fine, coarse, fs, cs)[2]
    responses = []
    for bits in patterns:
        mask = fixed.copy()
        mask[uncertain] = np.unpackbits(
            np.frombuffer(bits, dtype="u1"), count=samples.shape[1]
        )
        tp = np.count_nonzero(mask & truth)
        fp = np.count_nonzero(mask) - tp
        fn = np.count_nonzero(truth) - tp
        grid = tp >= audit.GRID_TARGET * (tp + max(fp, fn))
        predicted, ps = _labels(mask)
        _, overlap, found, _ = objects._links(fine, predicted, fs, ps)
        matched = np.count_nonzero(found & stable)
        false = np.count_nonzero(overlap[1:] == 0)
        passed = matched >= audit.ISLAND_TARGET * stable.sum() and false == 0
        responses.append((grid, passed, fn, fp, matched, false))
    grid, passed, fn, fp, matched, false = np.asarray(responses)[idx].T
    return grid.astype(bool), passed.astype(bool), fn, fp, matched, false


def _endpoint(x, c, w, minimum, *, neutral=False):
    """Resolve the floating-point endpoint of each mixture cell by cell.

    For the ionized end, a model with a single cell above its own
    one-ion-ULP bound divided by the smallest positive mixture weight
    rules out every mixture containing that model. Compute the actual
    weighted field for every remaining ambiguous case. Near unity a
    contribution can round away, so also evaluate those ties explicitly.
    """
    flat = x.reshape(len(x), -1)
    if neutral:
        large = (1 - flat.min(axis=1)) * minimum > 8 * np.finfo(float).eps
        uncertain = flat[~large].min(axis=0, initial=1.0) < 1
    else:
        limit = (1.0 - np.nextafter(c, 0.0) / c).ravel()
        large = np.any(flat * minimum > limit, axis=1)
        uncertain = flat[~large].max(axis=0, initial=0.0) > limit
    result = (w @ large) == 0
    if np.any(result) and np.any(uncertain):
        subset = flat[:, uncertain]
        ix = np.flatnonzero(result)
        for start in range(0, len(ix), 1024):
            ids = ix[start : start + 1024]
            values = w[ids] @ subset
            result[ids] = np.all(
                values >= 1.0 if neutral else values <= limit[uncertain], axis=1
            )
    return result


def _literal_power(row):
    """Use the ordinary auditor's treatment for zero reference power."""
    errors = []
    for q in row["bins"]:
        if q["signed_raw"] is None:
            errors.append(0.0 if q["pass"] else np.inf)
        elif q["signed_normalized"] is None:
            errors.append(abs(q["signed_raw"]))
        else:
            errors.append(max(abs(q["signed_normalized"]), abs(q["signed_raw"])))
    cost = np.minimum(np.log1p(np.asarray(errors) / audit.POWER_TOL), 4).mean()
    return row["primary_pass"], row["pass"], cost


def _power(x, y, c, weights, mass, truth_mass):
    grams = _gram(x, y, c)
    if grams is None:
        result = [
            _literal_power(audit._power(np.tensordot(w, x, axes=1), y, c, 2.0 * len(c)))
            for w in weights
        ]
        primary, power, cost = np.array(result).T
        return primary.astype(bool), power.astype(bool), cost
    p = np.stack([((weights @ g) * weights).sum(1) for g in grams], axis=1)
    norm = p * (truth_mass / np.maximum(mass[:, None], 1e-100)) ** 2
    err = np.maximum(abs(p - 1), abs(norm - 1))
    # A zero forecast fails every nonzero shell with unit fractional error.
    primary = (err[:, : max(0, (len(c) - 2) // 4)] <= audit.POWER_TOL).all(1)
    power = (err <= audit.POWER_TOL).all(1)
    cost = np.minimum(np.log1p(err / audit.POWER_TOL), 4).mean(1)
    return primary, power, cost


def evaluate(rows, w):
    """Score convex combinations of forecasts whose individual ledgers close."""
    weights = np.asarray(w, dtype=float)
    if not (
        weights.ndim == 2
        and len(weights)
        and np.all(weights >= 0)
        and np.allclose(weights.sum(1), 1, atol=1e-14, rtol=0)
    ):
        raise ValueError("Expected convex weights")
    minimum = weights[weights > 0].min()
    for case, _, y, yc, _, c, t, x, q in rows:
        if (
            x.shape != (weights.shape[1], *y.shape)
            or q.shape != (len(x),)
            or not np.isfinite(x).all()
            or np.any((x < 0) | (x > 1))
            or not np.isfinite(q).all()
            or np.any(q < 0)
        ):
            raise ValueError("Mismatched or invalid predictions")
        mv = np.average(y, weights=c)
        m = weights @ ((x * c).sum((1, 2, 3)) / c.sum())
        vol = np.abs(weights @ x.mean(axis=(1, 2, 3)) - y.mean())
        mass = np.abs(m - mv)
        mean = (vol <= 0.001) & (mass <= 0.001)
        reserve = np.abs(weights @ q - t) <= max(
            audit.RESERVE_RTOL * t, audit.RESERVE_ATOL_PER_H
        )
        grid, passed, fn, fp, matched, false = _components(x, y, yc, weights)
        floor = audit._roundoff_ionized(y, c)
        ionized = _endpoint(x, c, weights, minimum)
        neutral = _endpoint(x, c, weights, minimum, neutral=True)
        endpoint = (ionized == floor) & (neutral == np.all(y == 1))
        if floor:
            primary = power = ionized
            cost = np.zeros(len(weights))
        else:
            primary, power, cost = _power(x, y, c, weights, m, mv)
        joint = mean & grid & passed & power & reserve & endpoint
        yield (
            case[0],
            np.stack(
                (
                    joint,
                    mean,
                    grid,
                    passed,
                    power,
                    reserve,
                    endpoint,
                    primary,
                    fn,
                    fp,
                    matched,
                    false,
                    mass,
                    vol,
                    cost,
                )
            ),
        )


def _cost(t):
    joint, mean, grid, ob, p, res, _, primary, fn, fp, matched, false, m, v, loss = t
    return joint + (
        0.5 * ob
        + 0.5 * p
        + 0.4 * primary
        + 0.4 * grid
        + 0.4 * res
        + 0.25 * mean
        + 0.5 * matched
        - 0.6 * false
        - 0.025 * (fn + fp)
        - 50 * m
        - 20 * v
        - loss
    )


def _folds(seeds):
    shuffled = np.random.default_rng(_SEED).permutation(sorted(set(seeds)))
    return {int(seed): i % _FOLDS for i, seed in enumerate(shuffled)}


def _load(root, refs, names, ids):
    """Check sealed files, model IDs and physical inputs before scoring."""
    for panel in _PANELS:
        folders = []
        for model in names:
            digest = ids[model]
            folder = root / panel / digest
            receipt = forecasts._receipt(folder / "forecast.json")
            if receipt["model_sha256"] != digest or receipt["panel"] != panel:
                raise ValueError("Inconsistent frozen forecast receipt")
            folders.append(folder)
        for name, case in forecasts._cases(panel).items():
            s, c = forecasts._native(case)
            y, bud, _ = forecasts._reference(refs / panel, case, 1536, s, c)
            yc = forecasts._reference(refs / panel, case, 384, s, c)[0]
            s_hash, c_hash = map(forecasts.teacher._digest, (s, c))
            fields = []
            reserve = []
            for model, folder in zip(names, folders, strict=True):
                with np.load(folder / (name + ".npz"), allow_pickle=False) as data:
                    if (
                        str(data["source_sha256"]) != s_hash
                        or str(data["capacity_sha256"]) != c_hash
                        or str(data["model_sha256"]) != ids[model]
                        or not np.array_equal(data["scales"], forecasts.SCALES)
                    ):
                        raise ValueError("Mismatched prediction inputs")
                    fields.append(data["xhi"][2])
                    reserve.append(float(data["reserve"][2]))
            x = np.stack(fields)
            q = np.asarray(reserve)
            emitted = s.sum(dtype=np.longdouble)
            absorbed = ((1 - x) * c).sum((1, 2, 3), dtype=np.longdouble)
            if np.any(
                abs(emitted - absorbed - q) > audit.LEDGER_TOL * (emitted or c.sum())
            ):
                raise ValueError("Open photon ledger in input forecasts")
            yield case, name, y, yc, s, c, bud / c.sum(), x, q / c.sum()


def _audit(row, w):
    """Rescore one mixture by materializing the nominal field."""
    case, _, y, yc, s, c, t, x, q = row
    field = np.tensordot(w, x, axes=1)
    record = audit.assess(
        field,
        y,
        yc,
        s,
        c,
        case[2],
        2.0 * len(c),
        {"predicted_unabsorbed": float(w @ q) * c.sum()},
        t * c.sum(),
    )
    gates = record["gates"]
    if not gates["ledger"]:
        raise ValueError("A selected mixture failed photon closure")
    mask, islands, power = record["mask"], record["islands"], record["power"]
    floor = power["reference_within_one_ulp_of_ionized"]
    loss = 0.0 if floor else _literal_power(power)[2]
    return np.array(
        [
            record["scientific_pass"],
            *[gates[k] for k in METRICS[1:7]],
            power["primary_pass"],
            mask["fn"],
            mask["fp"],
            islands["stable_teacher_islands_recovered"],
            islands["false_islands"],
            abs(record["mass_xhi"] - record["reference_mass_xhi"]),
            abs(record["mean_xhi"] - record["reference_xhi"]),
            loss,
            record["mae"],
            islands["stable_teacher_islands"],
            floor,
            not floor and power["primary_pass"],
            not floor and power["pass"],
        ],
        dtype=float,
    )


def _summary(rows, weights, expected):
    total = sum(_audit(r, w) for r, w in zip(rows, weights, strict=True))
    if not np.allclose(total[: len(METRICS)], expected, rtol=1e-10, atol=1e-10):
        raise ValueError("Selected mixture differs from the ordinary auditor")
    metrics = (
        *METRICS,
        "field_mae",
        "stable",
        "reference_floor",
        "measurable_primary",
        "measurable_power",
    )
    result = {}
    for key, value in zip(metrics, total, strict=True):
        result[key] = (
            round(float(value / len(rows)), 10)
            if key.endswith("_mae") or key == "log_power_cost"
            else int(value)
        )
    result["score"] = round(float(_cost(total[: len(METRICS)])), 8)
    return result


def _replay(rows, names):
    seeds = [r[0][0] for r in rows]
    grouped = _folds(seeds)
    modulo = {seed: seed % _FOLDS for seed in grouped}
    w = np.stack(list(lattice(len(names))))
    counts = np.zeros((2, _FOLDS, len(METRICS), len(w)))
    for seed, v in evaluate(rows, w):
        counts[0, grouped[seed]] += v
        counts[1, modulo[seed]] += v

    def mixture(i):
        return {name: float(v) for name, v in zip(names, w[i], strict=True) if v}

    def single(i):
        return {
            "weights": mixture(i),
            **_summary(rows, itertools.repeat(w[i], len(rows)), total[:, i]),
        }

    def crossfit(folds, partitions):
        pooled = partitions.sum(0)
        out = np.zeros(len(METRICS))
        per_field = []
        choices = []
        for fold, part in enumerate(partitions):
            i = int(_cost(pooled - part).argmax())
            out += part[:, i]
            per_field.append(w[i])
            choices.append(
                {
                    "fold": fold,
                    "seeds": sum(k == fold for k in folds.values()),
                    "fields": sum(folds[z] == fold for z in seeds),
                    "weights": mixture(i),
                }
            )
        return {
            "folds": choices,
            "oof": _summary(rows, [per_field[folds[z]] for z in seeds], out),
        }

    total = counts[1].sum(0)
    return {
        "schema": "frozen-nominal-simplex-v1",
        "fields": len(rows),
        "seeds": len(grouped),
        "models": len(names),
        "candidates": len(w),
        "step": 1 / _UNITS,
        "baseline": single(names.index(_BASELINE)),
        "best": single(int(_cost(total).argmax())),
        "permuted_seed": _SEED,
        "grouped": crossfit(grouped, counts[0]),
        "exploratory_seed_modulo": crossfit(modulo, counts[1]),
    }


def replay(forecast_root, references):
    """Search v6 forecasts and hold all coevals of an initial seed together."""
    plan = json.loads((forecast_root / "selection.json").read_text())
    ids = {name: row["model"] for name, row in plan["development"].items()}
    names = sorted(ids)
    if (
        _BASELINE not in ids
        or len(set(ids.values())) != len(ids)
        or any(
            not isinstance(v, str)
            or len(v) != 64
            or any(c not in "0123456789abcdef" for c in v)
            for v in ids.values()
        )
    ):
        raise ValueError("Invalid frozen model set")
    return _replay(list(_load(forecast_root, references, names, ids)), names)


def main(argv=None):
    """Write deterministic aggregate scores and per-fold selected weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecasts", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    write(args.output, replay(args.forecasts, args.references))


if __name__ == "__main__":
    main()
