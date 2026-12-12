"""Fit the face residual from frozen, source-only CNN proposals."""

import numpy as np
from scipy.special import expit

from . import island_aperture as net
from . import island_geometry_model as geometry
from . import island_learned_inventory as inventory
from . import island_projected_training as train


def examples(model, rows, *, stages=(8, 12, 16, 20, 24, 28, 30, 31, 32)):
    """Reconstruct the inputs independently of measured mass, keeping targets separate."""
    for row in rows:
        s, c = inventory._fields(row["s"], row["c"])
        geom = {k: row[k] for k in ("redshift", "box_len", "periods")}
        head = model["geometry"].get("response_inventory", model["parent"]["inventory"])
        xs, ys, _ = inventory.curve(head, s, c, **geom)
        for k, y in zip(row["stages"], row["xhi_stages"], strict=True):
            if k not in stages:
                continue
            source = s * (int(k) / 32)
            energy = float(source.sum(dtype=np.longdouble) / c.sum(dtype=np.longdouble))
            mass, _ = inventory._mass_at(head, source, c, xs, ys, energy, **geom)
            if not 0.0004 < mass < 0.999:
                continue
            x, u, pieces, channels = geometry._components(
                model, source, c, mass, **geom
            )
            x = geometry._front(model, x, u, pieces, channels, c, mass)
            f = net.features(source, c, geom["redshift"], u, *pieces, x)
            yield {
                "f": f,
                "x": x,
                "rho": c / c.mean(),
                "u": u,
                "y": y,
                "k": int(k),
                "seed": row["seed"],
                "arm": row["arm"],
            }


def _backward(w, states, d):
    x, a, h = states
    d = d.reshape(-1, 1).astype("f")
    dh = (d @ w[4].T) * (1 - h * h)
    da = (dh @ w[2].T) * (1 - a * a)
    return [x.T @ da, da.sum(0), a.T @ dh, dh.sum(0), h.T @ d, d.sum(0)]


def _loss_gradient(logits, u, c, y, sp, front=False):
    # The implicit shift that recovers the target mass must also be
    # differentiated in the volume-mean term.
    _, d = train._objective(logits, u, y, c, sp)
    x = train._capped_odds(logits, u, c, np.average(y, weights=c))
    ratio = np.divide(x, u, out=np.zeros_like(x), where=u > 0)
    velocity = x * (1 - ratio)
    diff = np.mean(x - y)
    normal = velocity * c
    if normal.sum() > 1.0e-13:
        g = 0.3 * velocity * (diff / np.hypot(diff, 0.0008)) / x.size
        if front:
            # Smooth-label BCE on the same continuous xHI field. The
            # 0.025 temperature is folded into the gradient coefficient.
            error = expit((x - 0.9) / 0.025) - expit((y - 0.9) / 0.004)
            g += 6 * velocity * error / max(1.0, (u > 0.85).sum())
        d += g - normal * (g.sum() / normal.sum())
    return d


def _pack(data, mean, std):
    for q in data:
        f = net._normalize(q["f"], mean, std)
        yield f, net._logits(q["x"], q["u"]), q["u"], q["rho"], q["y"]


def fit(
    data,
    *,
    steps=12000,
    spectral_weight=0.02,
    batch=None,
    gain=0.75,
    spectral_epochs=0,
    front=False,
):
    """Full-volume spectral training or sampled large-volume pointwise training."""
    if (
        not data
        or steps < 1
        or not 0 < gain <= 1
        or (batch is not None and (batch < 1 or spectral_weight))
        or spectral_epochs < 0
    ):
        raise ValueError("Invalid aperture training data, schedule or minibatch")
    rng = np.random.default_rng(9821)
    feats = np.concatenate([row["f"][::5] for row in data], 0)
    mean = feats.mean(axis=0)
    std = feats.std(axis=0).clip(0.02)
    hidden = 32
    w = []
    for n, m in [(feats.shape[1], hidden), (hidden, hidden), (hidden, 1)]:
        initial = (
            rng.normal(size=(n, m)) * (0.03 if m == 1 else 0.8) / np.sqrt(n)
        ).astype("f")
        w.extend([initial, np.zeros(m, "f")])
    moments = [np.zeros_like(a) for a in w]
    variance = [np.zeros_like(a) for a in w]
    pack = list(_pack(data, mean, std))
    # Train on cheap samples first at L256. Only full, three-dimensional
    # exposures qualify for the spectral loss, never the sampled rows.
    finals = [j for j, row in enumerate(data) if row["k"] == 32 and row["y"].ndim == 3]
    extra = spectral_epochs * len(finals)
    for i in range(1, steps + extra + 1):
        if (i - 1) % len(pack) == 0:
            order = rng.permutation(len(pack))
        fine = i > steps
        j = (
            finals[(i - steps - 1) % len(finals)]
            if fine
            else order[(i - 1) % len(pack)]
        )
        f, logits, u, c, y = pack[j]
        if not fine and batch and y.size > batch:
            idx = rng.integers(y.size, size=batch)
            f = f[idx]
            logits, u, c, y = (g.ravel()[idx] for g in (logits, u, c, y))
        z, h = net._forward(f, w, True)
        grad = _loss_gradient(
            logits + z.reshape(logits.shape),
            u,
            c,
            y,
            0.02 if fine else spectral_weight,
            front,
        )
        rate = (
            0.00016
            if fine
            else 0.002 * (0.08 + 0.92 * (1 + np.cos(np.pi * i / steps)) / 2)
        )
        for a, m, v, g in zip(w, moments, variance, _backward(w, h, grad), strict=True):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            a -= rate * (m / (1 - 0.9**i)) / (np.sqrt(v / (1 - 0.999**i)) + 1.0e-7)
    if not all(np.isfinite(v).all() for v in w):
        raise ValueError("Nonfinite aperture fit")
    return {
        "schema": net.SCHEMA,
        "mean": mean.tolist(),
        "scale": std.tolist(),
        "weights": [q.tolist() for q in w],
        "steps": steps,
        "volumes": len(data),
        "spectral_weight": spectral_weight,
        "batch": batch,
        "gain": gain,
        "full_spectral_steps": extra,
        "front": front,
        "training_seeds": sorted({int(q["seed"]) for q in data}),
    }


def _metrics(x, row):
    from . import island_v3_study as study

    y, c = row["y"], row["rho"]
    powers = study._power(x, y, c, 256.0)
    objects = study._islands(x > 0.9, y > 0.9, y > 0.9)
    tp = int(np.count_nonzero((x > 0.9) & (y > 0.9)))
    grid = tp >= study.GRID_TARGET * max(
        np.count_nonzero(x > 0.9), np.count_nonzero(y > 0.9)
    )
    return {
        "mae": float(np.mean(np.abs(y - x))),
        "primary": bool(powers["primary_pass"]),
        "power": bool(powers["pass"]),
        "grid": bool(grid),
        "wrong_cells": int(np.count_nonzero((x > 0.9) != (y > 0.9))),
        "false": objects["false_islands"],
        "missed": objects["stable_teacher_islands"]
        - objects["stable_teacher_islands_recovered"],
    }


def _select(folds):
    """Require useful spatial changes before enabling this head on the holdouts."""

    def delta(key):
        return sum(r["trial"][key] - r["control"][key] for r in folds)

    return (
        bool(folds)
        and delta("mae") < 0
        and all(delta(k) >= 0 for k in ("primary", "power", "grid"))
        and all(delta(k) <= 0 for k in ("wrong_cells", "false", "missed"))
    )


def _thin(row, rng):
    if row["k"] == 32 or row["x"].size <= 65536:
        return row
    idx = rng.choice(row["x"].size, size=65536, replace=False)
    small = {k: row[k].ravel()[idx] for k in ("x", "y", "rho", "u")}
    return {**row, **small, "f": row["f"][idx]}


def fit_l256(model, trajectories):
    """Hold each training IC out of the residual fit, with a shared frozen backbone.

    Only the six final training grids remain at full resolution. The selection
    diagnostics use per-dose proposals and all fine components as the target.
    The separate paired study uses ordered predictions and both teacher orders.
    """
    from . import island_spatial_gadi as spatial
    from . import island_v3_gadi_data as data

    seeds = set(spatial.FIT_SEEDS)
    expected = {(seed, arm) for seed in seeds for arm in data.ARMS}

    def valid():
        for row in trajectories():
            key = row["seed"], row["arm"]
            if key not in expected or tuple(row["stages"]) != (0, *spatial.STAGES):
                raise ValueError("Wrong response training trajectory")
            expected.remove(key)
            yield row
        if expected:
            raise ValueError("Missing response training trajectory")

    rng = np.random.default_rng(1637)
    rows = [_thin(r, rng) for r in examples(model, valid(), stages=spatial.STAGES)]
    finals = [r for r in rows if r["k"] == 32]
    report = {"accepted": False, "training_seeds": sorted(seeds), "folds": []}
    if len(finals) != 2 * len(seeds):
        report["reason"] = "No paired active support for all six final fields"
        return None, report

    def fitted(records):
        steps = 1200 if records[0]["x"].size >= 65536 else 24
        kwargs = {
            "steps": steps,
            "batch": 2048,
            "spectral_weight": 0,
            "spectral_epochs": 2,
        }
        head = fit(records, **kwargs)
        head["early"] = fit(records, **kwargs, front=True, gain=0.87)
        return head

    for seed in sorted(seeds):
        head = fitted([r for r in rows if r["seed"] != seed])
        for row in finals:
            if row["seed"] != seed:
                continue
            x, rho = row["x"], row["rho"]
            mass = float(np.average(x, weights=rho))
            trial = net.correct(head, row["f"], x, row["u"], rho, mass)
            report["folds"].append(
                {
                    "seed": int(seed),
                    "arm": row["arm"],
                    "control": _metrics(x, row),
                    "trial": _metrics(trial, row),
                }
            )
    report["accepted"] = _select(report["folds"])
    if not report["accepted"]:
        return None, report
    result = fitted(rows)
    return result, report


def pair(data):
    """Fit two residuals, conditioning the front loss on ionization stage at inference."""
    head = fit(data)
    head["early"] = fit(data, steps=16000, spectral_weight=0.016, gain=0.87, front=True)
    return head
