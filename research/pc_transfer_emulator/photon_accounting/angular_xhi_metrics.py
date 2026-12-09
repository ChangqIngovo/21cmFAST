"""All-cell and threshold-conditioned comparisons of paired neutral fractions."""

import numpy as np

CORE_THRESHOLD = 0.9
_DELTA_BIN_UPPER = (0.0, 1e-6, 1e-3, 1e-2, 0.05, 0.1, 0.5)


def _distribution(values: np.ndarray) -> dict:
    keys = ("min", "p05", "p50", "p95", "max")
    if not values.size:
        return dict.fromkeys((*keys, "mean"))
    quantiles = np.percentile(values, [0, 5, 50, 95, 100]).tolist()
    return {**dict(zip(keys, quantiles, strict=True)), "mean": float(values.mean())}


def region_stats(x96_values: np.ndarray, x384_values: np.ndarray) -> dict:
    """Measure signed and absolute continuous differences on aligned cells.

    Parameters
    ----------
    x96_values, x384_values : np.ndarray
        Equal-shaped samples of neutral fraction at 96 and 384 directions.

    Returns
    -------
    dict
        Counts, distributions of each field, and volume-weighted errors. The
        signed difference is xHI(384) minus xHI(96). Empty samples have null
        moments and quantiles. Histogram upper bounds are inclusive, with
        null denoting the open-ended final bin.
    """
    a = np.asarray(x96_values, dtype=np.float64)
    b = np.asarray(x384_values, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("Paired xHI samples must have identical shapes")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Paired xHI samples must be finite")

    delta = b - a
    absolute = np.abs(delta)
    bin_ids = np.searchsorted(_DELTA_BIN_UPPER, absolute.ravel(), side="left")
    counts = np.bincount(bin_ids, minlength=len(_DELTA_BIN_UPPER) + 1)
    p50, p95, maximum = (
        np.percentile(absolute, [50, 95, 100]).tolist()
        if a.size
        else (None, None, None)
    )
    return {
        "cells": int(a.size),
        "unequal_cells": int(np.count_nonzero(delta)),
        "bias_384_minus_96": float(delta.mean()) if a.size else None,
        "mean_abs_delta": float(absolute.mean()) if a.size else None,
        "rms_delta": float(np.sqrt(np.mean(np.square(delta)))) if a.size else None,
        "abs_delta_p50": p50,
        "abs_delta_p95": p95,
        "abs_delta_max": maximum,
        "x96": _distribution(a),
        "x384": _distribution(b),
        "abs_delta_histogram": {
            "upper_bounds_inclusive": [*_DELTA_BIN_UPPER, None],
            "counts": counts.tolist(),
        },
    }


def compare_fields(x96: np.ndarray, x384: np.ndarray) -> dict:
    """Compare every grid cell, then divide the field by the two neutral masks.

    Parameters
    ----------
    x96, x384 : np.ndarray
        Aligned three-dimensional fields of neutral fraction.

    Returns
    -------
    dict
        Full-field statistics, four disjoint regional summaries at xHI > 0.9,
        and paired-mask overlap at three thresholds.
    """
    x96 = np.asarray(x96)
    x384 = np.asarray(x384)
    if x96.ndim != 3 or not x96.size:
        raise ValueError("Expected nonempty three-dimensional xHI fields")
    regions = {"all": region_stats(x96, x384)}
    a, b = x96 > CORE_THRESHOLD, x384 > CORE_THRESHOLD
    for name, mask in (
        ("neither", ~a & ~b),
        ("both", a & b),
        ("only_96", a & ~b),
        ("only_384", ~a & b),
    ):
        regions[name] = region_stats(x96[mask], x384[mask])

    scan = []
    for threshold in (0.85, CORE_THRESHOLD, 0.95):
        a, b = x96 > threshold, x384 > threshold
        count_a, count_b = int(a.sum()), int(b.sum())
        shared = int(np.count_nonzero(a & b))
        union = count_a + count_b - shared
        scan.append(
            {
                "threshold": threshold,
                "shared_cells": shared,
                "only_96_cells": count_a - shared,
                "only_384_cells": count_b - shared,
                "neither_cells": int(a.size) - union,
                "iou": shared / union if union else None,
            }
        )
    return {"regions": regions, "threshold_scan": scan}
