"""Forecast neutral fractions with a monotone native fluence response.

The shape of every spatial response is determined by source distribution and
hydrogen capacity. Varying only the source amplitude advances a common fluence
coordinate so the allocated ionizations match the independent escape ledger.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from research.pc_analytic_emulator.late_candidate import local_bound
from research.pc_transfer_emulator import source_limited

from . import island_emulator as old
from . import island_escape_budget as budget
from . import island_transport_surrogate as transport

SCHEMA = "native-monotone-illumination-v2"
_BLOCK = 32768
_PER_PIVOT = 64
_MARGIN = 3  # native timesteps beyond the requested energy for the finite-dose readout
_MAX_HORIZON = 2.0


def _fields(source, capacity, z, box):
    s, c = (np.asarray(v, dtype=np.float64) for v in (source, capacity))
    if (
        s.ndim != 3
        or s.shape != c.shape
        or len(set(c.shape)) != 1
        or not 8 <= len(c) <= 128
        or not np.isfinite(s).all()
        or not np.isfinite(c).all()
        or s.min() < 0
        or c.min() <= 0
        or not np.isfinite(z)
        or z < 0
        or not np.isfinite(box)
        or box <= 0
    ):
        raise ValueError(
            "Expected native counts on a periodic cubic grid of size 8 to 128"
        )
    return s, c


def _horizon(scale):
    """Use the same absolute yield lattice whenever a source is rescaled."""
    needed = _MARGIN + np.ceil(max(1.0, scale) * _PER_PIVOT)
    return min(_MAX_HORIZON, float(needed) / _PER_PIVOT)


def _history(anchor, c, angles, horizon, periods=8):
    # Capture all angular arrival events at fixed yield intervals. Both the
    # neutral field and the independent escape ledger use the same source rays.
    steps = round(_PER_PIVOT * horizon)
    fractions = np.arange(1, steps + 1) / steps
    # The escape onset needs much finer time sampling than the spatial response.
    tail_steps = 64 * steps
    escape_times = np.arange(1, tail_steps + 1) / tail_steps
    event = transport.transport_features(
        anchor * horizon,
        c,
        directions=angles,
        diffuse_fraction=0.1,
        times=fractions,
        escape_times=escape_times,
        periods=periods,
    )
    event["escape_times"] = escape_times
    ref_index = _PER_PIVOT - 1
    return event, fractions, ref_index


def _basis(anchor, c, z, box, raw, derivative):
    u = local_bound(anchor, c, z, box)
    smooth = gaussian_filter(raw, 0.8, mode="wrap")
    scatter = np.sqrt(
        np.maximum(0, gaussian_filter(raw**2, 0.8, mode="wrap") - smooth**2)
    )
    return u, [
        np.ones_like(u),
        raw,
        raw**2,
        np.sin(np.pi * raw),
        u,
        np.tanh(np.log(c / c.mean())),
        np.tanh(np.log1p(anchor / c)),
        np.log1p(derivative),
        smooth,
        scatter,
        raw * smooth,
        raw * scatter,
        np.exp(-16 * abs(raw - 0.9)),
    ]


def _canonical(anchor, c, z, box, angles, horizon, periods=8):
    event, fractions, ref = _history(anchor, c, angles, horizon, periods)
    at = event["history"][ref]
    delta = (fractions[ref] - fractions[ref - 1]) * horizon
    rate = np.maximum(0.0, (event["history"][ref - 1] - at) / delta)
    upper, cols = _basis(anchor, c, z, box, at, rate)
    disclosure = {
        "times": event["escape_times"],
        "escape_history_per_H": event["extra_escape_history_per_H"],
        "anchor_emitted_per_H": horizon * _energy(anchor, c),
        "escape_rate_per_H": event["escape_rate_per_H"],
    }
    return event, fractions, ref, upper, cols, disclosure


def _energy(s, c):
    return float(s.sum(dtype=np.longdouble) / c.sum(dtype=np.longdouble))


def fit(
    samples,
    *,
    redshift=6.5,
    box_len=256.0,
    training_seeds=None,
    directions=1536,
    extra_exposures=None,
):
    """Fit the illumination correction exclusively on the prespecified native realizations."""
    rows = list(samples)
    allowed = set(old.SPLITS["train"] if training_seeds is None else training_seeds)
    if not rows or any(row[0] not in allowed for row in rows):
        raise ValueError("Missing training data or unexpected training seed")
    ref_yields = [_energy(*_fields(row[1], row[2], redshift, box_len)) for row in rows]
    nonzero = [value for value in ref_yields if value > 0]
    if not nonzero:
        raise ValueError(
            "At least one training field must have positive emitted photons"
        )
    pivot = float(np.median(nonzero))
    angles = directions
    gram, rhs, histories, dims = None, None, [], set()
    for (seed, source, capacity, _, _, fine, coarse), energy in zip(
        rows, ref_yields, strict=True
    ):
        s, c = _fields(source, capacity, redshift, box_len)
        dims.add(len(c))
        fine, coarse = (old._field(x, c.shape) for x in (fine, coarse))
        if energy == 0:
            histories.append(None)
            continue
        # All spatial descriptors refer to this same physical yield; changing
        # the input normalization cannot change the learned shielding pattern.
        anchor = s * (pivot / energy)
        horizon = _horizon(energy / pivot)
        event, fractions, _, u, columns, disclosure = _canonical(
            anchor, c, redshift, box_len, angles, horizon
        )
        histories.append(disclosure)
        if abs(energy - pivot) > 0.1 * pivot:
            continue
        # Compare the supervision and prediction at the same emitted energy.
        dose = energy / (pivot * horizon)
        j = int(np.clip(np.searchsorted(fractions, dose), 1, len(fractions) - 1))
        t = np.clip(
            (dose - fractions[j - 1]) / (fractions[j] - fractions[j - 1]), 0.0, 1.0
        )
        raw = (1.0 - t) * event["history"][j - 1] + t * event["history"][j]
        # At the reference yield, infer a continuous residual inside the
        # optically active interval. Clamped saturated cells keep their margin.
        ids, _ = old._draw(
            np.random.default_rng(seed), np.clip(raw, 0, 1), fine, _BLOCK
        )
        valid = u.ravel()[ids] > 0.03
        idx = ids[valid]
        if not idx.size:
            continue
        design = np.column_stack([v.ravel()[idx] for v in columns])
        target = fine.ravel()[idx] - raw.ravel()[idx]
        wt = (1 + 6 * np.exp(-abs(fine.ravel()[idx] - 0.9) / 0.05)) * (
            0.5 + 0.5 * (1 - abs(fine.ravel()[idx] - coarse.ravel()[idx]))
        )
        wt /= wt.sum()
        if gram is None:
            gram = np.zeros((len(columns), len(columns)))
            rhs = np.zeros(len(columns))
        gram += (design.T * wt) @ design
        rhs += design.T @ (wt * target)
    if len(dims) != 1 or gram is None:
        raise ValueError(
            "Training requires one geometry and active cases around the reference yield"
        )
    coeff = np.linalg.solve(gram + np.eye(len(rhs)) * 0.003 * len(rows), rhs)
    trajectories = None
    if extra_exposures is not None:
        trajectories = []
        for (_, _, c, _, _, _, _), cases in zip(rows, extra_exposures, strict=True):
            record = []
            for dose, field, remaining in cases:
                if not 0 < dose < 32 or not np.isfinite(remaining) or remaining < 0:
                    raise ValueError("Invalid cumulative training exposure")
                old._field(field, c.shape)
                record.append((dose / 32, remaining))
            trajectories.append(record)
    inventory = budget.fit(
        rows,
        redshift=redshift,
        box_len=box_len,
        training_seeds=allowed,
        escape_proxies=histories,
        anchor=pivot,
        trajectories=trajectories,
    )
    return {
        "schema": SCHEMA,
        "training_seeds": sorted({row[0] for row in rows}),
        "box_len": box_len,
        "shape": [dims.pop()] * 3,
        "redshift": redshift,
        "pivot": pivot,
        "angles": angles,
        "readout": coeff.tolist(),
        "budget": inventory,
    }


def _configuration(model, c, box_len, threads):
    if threads is not None and (type(threads) is not int or threads < 1):
        raise ValueError("Expected a positive thread budget")
    if model["schema"] != SCHEMA or not np.isclose(
        model["box_len"] / model["shape"][0], box_len / len(c), rtol=1.0e-12, atol=0.0
    ):
        raise ValueError("Unexpected model or physical grid spacing")


def prepare(
    model,
    source,
    capacity,
    *,
    redshift=6.5,
    box_len=256.0,
    threads=None,
    max_source_scale=1.0,
    retain_front=False,
    periods=8,
    phase_mode="parent_phase",
):
    """Encode the source shape once for any normalization on this native field."""
    s, c = _fields(source, capacity, redshift, box_len)
    periods = transport.checked_periods(periods)
    if phase_mode not in ("parent_phase", "finite_pulse"):
        raise ValueError("Unknown finite dose phase parameterization")
    _configuration(model, c, box_len, threads)
    if not np.isfinite(max_source_scale) or max_source_scale < 1.0:
        raise ValueError("Maximum cached source multiplier must be finite and >=1")
    energy = _energy(s, c)
    if energy == 0:
        return {
            "anchor": s,
            "capacity": c,
            "energy": 0.0,
            "periods": periods,
            "phase_mode": phase_mode,
            "pivot": model["pivot"],
            "redshift": redshift,
            "box_len": box_len,
        }
    anchor = np.array(s * (model["pivot"] / energy), order="C")
    horizon = _horizon(energy * max_source_scale / model["pivot"])
    optical, fractions, ref, upper, cols, disclosure = _canonical(
        anchor, c, redshift, box_len, model["angles"], horizon, periods
    )
    correction = sum(coef * v for coef, v in zip(model["readout"], cols, strict=True))
    history = optical["history"]
    if "front_calibration" in model:
        from . import island_front_residual

        correction += island_front_residual.correction(
            model["front_calibration"], history, ref, upper, c, _PER_PIVOT
        )
    native_ref = np.clip(1 - history[ref] / np.maximum(upper, 1.0e-12), 0, 1)
    # Keep both endpoints fixed. Every learned cell correction is a monotone
    # piecewise-linear map of that cell's native nonlocal absorbed fraction.
    calibrated = np.clip(
        native_ref - np.clip(correction, -0.04, 0.04) / np.maximum(upper, 0.02), 0, 1
    )
    calibrated = np.where(
        (native_ref > 1.0e-6) & (native_ref < 1 - 1.0e-6), calibrated, native_ref
    )
    left_scale = calibrated / np.maximum(native_ref, 1.0e-12)
    right_scale = (1 - calibrated) / np.maximum(1 - native_ref, 1.0e-12)
    slab = np.empty((len(history) + 2, *c.shape), dtype=np.float32)
    slab[0], slab[-1] = 0.0, 1.0
    for j, (frac, field) in enumerate(zip(fractions, history, strict=True), start=1):
        u = local_bound(anchor * (horizon * frac), c, redshift, box_len)
        incoming = np.clip(1 - field / np.maximum(u, 1.0e-12), 0, 1)
        slab[j] = np.where(
            incoming <= native_ref,
            left_scale * incoming,
            1 - right_scale * (1 - incoming),
        )
    np.clip(slab, 0, 1, out=slab)
    np.maximum.accumulate(slab, axis=0, out=slab)
    state = {
        "anchor": anchor,
        "capacity": c,
        "energy": energy,
        "periods": periods,
        "phase_mode": phase_mode,
        "pivot": model["pivot"],
        "redshift": redshift,
        "box_len": box_len,
        "model": model,
        "horizon": horizon,
        "curve": slab,
        "budget": model["budget"],
        "response": budget.response_from_history(
            model["budget"],
            anchor,
            c,
            redshift=redshift,
            box_len=box_len,
            periods=periods if phase_mode == "finite_pulse" else 8,
            **disclosure,
        ),
    }

    if retain_front:
        state["front_context"] = (history, ref, upper, _PER_PIVOT)
    return state


def from_prepared(prepared, source_scale=1.0):
    """Apply a nonnegative multiplier to the original source and close its inventory.

    The nonlocal absorbed budget grows with donor surplus up to exhaustion.
    At fixed redistribution coordinate, its available receiving capacity falls
    as the local gas becomes ionized. Therefore this coordinate only advances
    with source yield, and every neutral grid fraction is nonincreasing.
    """
    if not np.isfinite(source_scale) or source_scale < 0:
        raise ValueError("Expected a finite nonnegative source multiplier")
    en = prepared["energy"] * source_scale
    c = prepared["capacity"]
    s = prepared["anchor"] * (en / prepared["pivot"])
    # The angular integrator evolves chronologically. Extending its terminal
    # yield on this fixed lattice preserves every earlier illumination knot.
    if "horizon" in prepared and _horizon(en / prepared["pivot"]) > prepared["horizon"]:
        return from_prepared(
            prepare(
                prepared["model"],
                s,
                c,
                redshift=prepared["redshift"],
                box_len=prepared["box_len"],
                periods=prepared.get("periods", 8),
                phase_mode=prepared.get("phase_mode", "parent_phase"),
            )
        )
    if en == 0:
        field = np.ones_like(c)
        return field, old._audit(s, c, field, 0.0)
    u = local_bound(s, c, prepared["redshift"], prepared["box_len"])
    atoms = c.sum(dtype=np.longdouble)
    photons = s.sum(dtype=np.longdouble)
    available = (c * u).sum(dtype=np.longdouble)
    surplus = max(np.longdouble(0), photons - (atoms - available))
    neutral_mass, reserve = budget.predict(
        prepared["budget"],
        s,
        c,
        upper=u,
        response=prepared["response"],
        redshift=prepared["redshift"],
        box_len=prepared["box_len"],
    )
    nonlocal_absorbed = max(0.0, surplus - reserve)
    if neutral_mass == 0.0:
        field = np.zeros_like(c)
    elif nonlocal_absorbed == 0:
        field = u
    else:
        # The proposed absorption is linear between consecutive curve knots.
        # Mass conservation therefore determines the position by interpolation.
        slab = prepared["curve"]
        left, right = 0, len(slab) - 1
        q = c * u
        # Extend the same physical curve if enough photons remain to advance
        # past its last sampled state. Its formal endpoint is used only after
        # reaching the global, yield-independent upper horizon.
        if (
            prepared.get("horizon", _MAX_HORIZON) < _MAX_HORIZON
            and np.sum(q * slab[-2]) < nonlocal_absorbed
        ):
            extra = (prepared["horizon"] + 0.125) * prepared["pivot"] / en
            extended = prepare(
                prepared["model"],
                s,
                c,
                redshift=prepared["redshift"],
                box_len=prepared["box_len"],
                periods=prepared.get("periods", 8),
                phase_mode=prepared.get("phase_mode", "parent_phase"),
                max_source_scale=max(1.0, extra),
            )
            return from_prepared(extended)
        while right - left > 1:
            mid = (left + right) // 2
            if np.sum(q * slab[mid]) < nonlocal_absorbed:
                left = mid
            else:
                right = mid
        start = np.asarray(slab[left], dtype=np.float64)
        end = np.asarray(slab[right], dtype=np.float64)
        a = np.sum(q * start, dtype=np.longdouble)
        width = np.sum(q * (end - start), dtype=np.longdouble)
        t = float(np.clip((nonlocal_absorbed - a) / width, 0, 1)) if width > 0 else 0.0
        field = u * (1.0 - (start + t * (end - start)))
    return field, old._audit(s, c, field, reserve)


def predict(
    model,
    source,
    capacity,
    frozen_field=None,
    frozen_reserve=None,
    *,
    redshift=6.5,
    box_len=256.0,
    threads=None,
    periods=8,
    phase_mode="parent_phase",
):
    """Forecast from native sources and hydrogen capacities at the requested yield."""
    s, c = _fields(source, capacity, redshift, box_len)
    periods = transport.checked_periods(periods)
    if phase_mode not in ("parent_phase", "finite_pulse"):
        raise ValueError("Unknown finite dose phase parameterization")
    _configuration(model, c, box_len, threads)
    direct = source_limited.predict(s, c, redshift, box_len=box_len)
    if direct is not None:
        x, r = direct
        audit = old._audit(s, c, x, r)
    else:
        x, audit = from_prepared(
            prepare(
                model,
                s,
                c,
                redshift=redshift,
                box_len=box_len,
                threads=threads,
                periods=periods,
                phase_mode=phase_mode,
            )
        )
    audit.update(
        encoder_threads=1,
        redshift_extrapolation=model.get("redshift", redshift) != redshift,
        geometry_extrapolation=model["shape"] != list(c.shape),
    )
    return x, audit
