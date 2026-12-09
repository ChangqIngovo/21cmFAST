"""Offline fitting of the screened moments and constrained power-spectrum residual."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from research.pc_field_emulator.evaluation import _shell_geometry

from . import island_distilled_emulator as parent_model
from .island_diffuse_operator import _basis, _moments
from .island_front_model import _capped_odds


def _cases(parent, samples, allowed):
    for row in samples:
        seed = int(row["seed"])
        if allowed is not None and seed not in allowed:
            raise ValueError("Calibration seed outside designated training set")
        s, c, y = (np.asarray(row[k], dtype=np.float64) for k in ("s", "c", "xhi"))
        if y.shape != c.shape or not np.isfinite(y).all() or y.min() < 0 or y.max() > 1:
            raise ValueError("Invalid spatial target")
        params = {k: row[k] for k in ("redshift", "box_len", "periods")}
        prior, _ = parent_model.predict(parent, s, c, **params)
        yield (
            seed,
            s,
            c,
            prior,
            y,
            params["redshift"],
            params["box_len"],
            params["periods"],
        )


def _solve(x, prior_logits, u, y, weights):
    rng = np.random.default_rng(13381973)
    dim = x.shape[1]
    width = 192
    m = {
        "mu": x.mean(0, dtype=float).tolist(),
        "sd": np.maximum(x.std(0, dtype=float), 0.04).tolist(),
        "w": (rng.normal(size=(dim, width)) * (1.45 / np.sqrt(dim))).tolist(),
        "b": rng.uniform(-1, 1, width).tolist(),
    }
    basis = _basis(x, m)
    coef = np.zeros(basis.shape[1])
    for _ in range(9):
        score = prior_logits + np.clip(basis @ coef, -8, 8)
        p = expit(score)
        pred = u * p
        d = u * p * (1.0 - p)
        dp = np.maximum(d, 0.002)
        err = pred - y
        wt = weights / np.sqrt(1 + (err / 0.065) ** 2)
        sprob = expit((pred - 0.9) / 0.032)
        tprob = expit((y - 0.9) / 0.032)
        grad = wt * err + 0.016 * weights * (sprob - tprob)
        curvature = wt + 0.016 / 0.032 * weights * sprob * (1.0 - sprob)
        a = basis.T @ (
            (dp**2 * curvature).astype(np.float32)[:, None] * basis
        ) + 0.75 * np.eye(len(coef))
        b = -basis.T @ (dp * grad).astype(np.float32) - 0.75 * coef
        coef += 0.8 * np.linalg.solve(a, b)
    m["coef"] = coef.tolist()
    return m


def _voxel_fit(rows):
    rng = np.random.default_rng(128549)
    groups = [[] for _ in range(5)]
    seen = set()
    for seed, s, c, prior, y, z, box, periods in rows:
        if np.max(y) < 1e-5 or np.min(y) > 0.99999:
            continue
        x, u, prior_logits = _moments(s, c, prior, z, box, periods)
        sel = np.flatnonzero(u.ravel() > 0.025)
        if not len(sel):
            continue
        w = (
            0.1
            + np.sqrt(np.maximum(0, y * (1 - y)))
            + 0.30 * np.exp(-(((y - 0.9) / 0.085) ** 2))
        ).ravel()
        prob = w[sel]
        prob /= prob.sum()
        sel = rng.choice(sel, min(640, len(sel)), p=prob, replace=False)
        for g, v in zip(
            groups,
            [
                x[sel],
                prior_logits.ravel()[sel],
                u.ravel()[sel],
                y.ravel()[sel],
                np.ones(len(sel)),
            ],
            strict=True,
        ):
            g.append(v)
        seen.add(seed)
    if not groups[0]:
        raise ValueError("Training requires a partially neutral calibration field")
    x, prior_logits, u, y, w = (np.concatenate(g).astype(np.float32) for g in groups)
    model = _solve(x, prior_logits, u, y, w)
    return {**model, "seeds": sorted(seen), "schema": "screened-moment-residual-v1"}


def _spectral_cases(model, rows, used_seeds=None):
    rng = np.random.default_rng(529038)
    cases = []
    for seed, s, c, prior, y, z, box, periods in rows:
        if y.max() < 0.025 or y.min() > 0.9999 or np.average(y, weights=c) < 0.01:
            continue
        if prior.max() <= 0 or prior.min() >= 1:
            continue
        features, upper, logits = _moments(s, c, prior, z, box, periods)
        original_shape = c.shape
        features = features.reshape(*c.shape, -1)
        # Fixed memory on large boxes. All moment features retain their complete
        # native neighbourhood, including periodic wrap before crop selection.
        if len(c) <= 24:
            regions = [(slice(None),) * 3]
        else:
            regions = [
                tuple(
                    slice(start, start + 16)
                    for start in rng.integers(0, len(c) - 15, size=3)
                )
                for _ in range(4)
            ]
        for region in regions:
            y0, c0, prior0, upper0, l0 = (
                v[region] for v in (y, c, prior, upper, logits)
            )
            if (
                y0.max() < 0.025
                or y0.min() > 0.9999
                or np.average(y0, weights=c0) < 0.01
            ):
                continue
            ind = np.flatnonzero(upper0.ravel() > 0.0001)
            ratio = np.sum(prior0 * c0) / np.sum(y0 * c0)
            if not len(ind) or not np.isfinite(ratio) or ratio < 0.05 or ratio > 20:
                continue
            n = len(c0)
            eligible, labels, mirror, idx, _ = _shell_geometry(
                n, box * n / original_shape[0]
            )
            yf = np.fft.rfftn(y0 * c0)
            spectrum = np.bincount(labels, weights=mirror * np.abs(yf[eligible]) ** 2)
            target = np.maximum(spectrum, 1e-20) * np.clip(ratio, 0.5, 2.0)
            truth = y0.ravel()[ind]
            voxel_weight = 1.0 + 3.0 * np.exp(-(((truth - 0.9) / 0.09) ** 2))
            rows0 = features[region].reshape(c0.size, -1)[ind]
            cases.append(
                (
                    _basis(rows0, model),
                    l0.ravel()[ind],
                    upper0.ravel()[ind],
                    c0.ravel()[ind],
                    truth,
                    np.zeros(c0.shape, np.float64),
                    ind,
                    np.sum(c0 * prior0),
                    eligible,
                    labels,
                    mirror,
                    idx,
                    target,
                    voxel_weight,
                )
            )
            if used_seeds is not None:
                used_seeds.add(seed)
    if not cases:
        raise ValueError("No nondegenerate fields for the spectral training objective")
    return cases


def _objective(w, cases, w0):
    loss = 0.0
    g = np.zeros(w.shape, np.float64)
    for (
        b,
        prior_logits,
        u,
        c0,
        y,
        cube,
        ix,
        total,
        eligible,
        labels,
        mirror,
        idx,
        yt,
        wet,
    ) in cases:
        logits = prior_logits + b @ w.astype(np.float32)
        x = _capped_odds(logits.astype(np.float64), u, c0, total / c0.sum())
        cube.ravel()[ix] = x * c0
        fft = np.fft.rfftn(cube)
        selected = fft[eligible]
        power = np.bincount(labels, weights=mirror * np.abs(selected) ** 2)
        ratio = np.log(np.maximum(power[idx], 1e-18) / yt[idx])
        # pseudo-Huber shell loss gives finite weight to over-ionized spectra.
        power_w = 0.85
        value = 0.05**2 * (np.sqrt(1 + (ratio / 0.05) ** 2) - 1)
        loss += power_w * value.mean()
        err = x - y
        loss += (
            (np.sqrt(1 + (err / 0.06) ** 2) - 1).dot(wet) * (0.06**2 / cube.size) * 4
        )
        gx = 4 * wet * err / np.sqrt(1 + (err / 0.06) ** 2) / cube.size
        near = expit((x - 0.9) / 0.032)
        tr = expit((y - 0.9) / 0.032)
        # Stable binary cross-entropy near the strong-neutral threshold.
        loss += (
            0.012
            * wet.dot(np.logaddexp(0, (x - 0.9) / 0.032) - tr * (x - 0.9) / 0.032)
            * 0.032
            / cube.size
        )
        gx += 0.012 * wet * (near - tr) / cube.size
        shell = np.zeros(len(power))
        shell[idx] = (
            power_w
            * ratio
            / np.sqrt(1 + (ratio / 0.05) ** 2)
            / (len(idx) * np.maximum(power[idx], 1e-18))
        )
        gradf = np.zeros_like(fft)
        gradf[eligible] = selected * shell[labels]
        gx += (
            2
            * cube.size
            * np.fft.irfftn(gradf, s=cube.shape, axes=(0, 1, 2)).ravel()[ix]
            * c0
        )
        # Account for the fitted common log-odds shift. Its derivative
        # cancels the weighted sum of the voxel derivatives at fixed mass.
        d = x * (1 - x / u)
        gv = d * (gx - c0 * (gx * d).sum() / max(1e-18, c0.dot(d)))
        g += b.T @ gv.astype(np.float32)
    l2 = 7e-7
    g = g / len(cases) + l2 * (w - 0.5 * w0)
    loss = loss / len(cases) + 0.5 * l2 * np.sum((w - 0.5 * w0) ** 2)
    return loss, g


def train(parent, calibration, spectral_cases, training_seeds=None):
    """Fit spatial and shell losses, then apply training-validated shrinkage."""
    allowed = set(map(int, training_seeds)) if training_seeds is not None else None
    first = _voxel_fit(_cases(parent, calibration, allowed))
    raw = np.asarray(first["coef"], dtype=np.float64)
    used_seeds = set(first["seeds"])
    cases = _spectral_cases(first, _cases(parent, spectral_cases, allowed), used_seeds)
    first["seeds"] = sorted(used_seeds)
    result = minimize(
        _objective,
        raw,
        jac=True,
        args=(cases, raw),
        method="L-BFGS-B",
        options={"maxiter": 44, "gtol": 2e-7, "ftol": 2e-10},
    )
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise FloatingPointError("Non-finite spectral fit")
    first["coef"] = (0.67 * (0.25 * raw + 0.75 * result.x)).tolist()
    first["fit_recipe"] = {
        "residual_scale": 0.67,
        "shell_loss_mixing": 0.75,
        "spectral_cases": len(cases),
        "spectral_iterations": int(result.nit),
    }
    return first
