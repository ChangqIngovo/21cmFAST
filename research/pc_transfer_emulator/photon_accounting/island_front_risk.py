"""Optional disagreement correction for the high-neutral front of a CNN ensemble.

The three CNNs share a photon budget. The two successive refinements give a
signed update and the original CNN provides a third estimate of uncertainty.
Smooth local isolation and weak-link scores limit the update around xHI=0.9.
All coefficients in this version are fixed pilot choices. There is no separate
classifier or teacher field at inference.
"""

import numpy as np
from scipy.special import expit, logit

from .island_front_model import _capped_odds

SCHEMA = "native-front-risk-v1"


def configuration() -> dict:
    """Record the pilot version and the six seeds used for calibration."""
    return {
        "schema": SCHEMA,
        "training_seeds": [96808001 + 4 * i for i in range(6)],
    }


def _support(raw):
    """Estimate isolation, local prominence and the presence of a narrow link."""
    isolated = np.ones_like(raw)
    first = second = third = np.zeros_like(raw)
    # Stream the six periodic faces, retaining the strongest three neighbours.
    for axis in range(3):
        for sign in (-1, 1):
            near = np.roll(raw, sign, axis)
            isolated *= expit((0.9 - near) / 0.02)
            third = np.maximum(third, np.minimum(second, near))
            second = np.maximum(second, np.minimum(first, near))
            first = np.maximum(first, near)
    peak = expit((raw - first - 0.03) / 0.03)
    link = expit((second - 0.925) / 0.015) * expit((0.88 - third) / 0.035)
    return isolated, peak, link


def apply(
    head: dict,
    raw: np.ndarray,
    upper: np.ndarray,
    c: np.ndarray,
    mass: float,
    before: np.ndarray,
    after: np.ndarray,
    anchor: np.ndarray,
) -> np.ndarray:
    """Correct a single ordered-dose proposal and restore its hydrogen budget.

    Parameters
    ----------
    head
        Versioned configuration from :func:`configuration`.
    raw, upper, c, mass
        Blended proposal, local upper bound, hydrogen weights and neutral
        mass fraction at this dose knot.
    before, after, anchor
        Predictions from the two successive CNN refinements and their
        frozen parent, each projected to the same neutral mass fraction.
    """
    if head.get("schema") != SCHEMA:
        raise ValueError("Unknown neutral-front correction")
    if any(a.shape != c.shape for a in (raw, upper, before, after, anchor)):
        raise ValueError("Neutral-front predictions must share one grid")
    if mass in (0.0, 1.0) or raw.max() < 0.5:
        return raw

    isolated, peak, link = _support(raw)
    refinement = after - before
    offset = anchor - raw
    # Large inter-model spread weakens the transfer from the newest CNN.
    agreement = 1 / np.sqrt(1 + (refinement / 0.03) ** 2 + (offset / 0.05) ** 2)
    front = 0.30 * refinement * agreement * (1 - isolated)
    # The local bound measures absorption by sources inside the cell.
    local = expit((0.98 - upper) / 0.005)
    late = expit((0.28 - mass) / 0.04)
    promotion = np.maximum(offset, 0) / np.sqrt(1 + (offset / 0.08) ** 2)
    scatter = (
        np.minimum(np.abs(refinement), 0.06)
        * np.sqrt(1 + (refinement / 0.06) ** 2)
        * agreement
    )
    detached = isolated * (
        -0.32 * np.clip(-offset, 0, 0.09)
        + 0.20 * local * promotion
        + late * (0.004 * local * peak + 0.10 * scatter)
    )
    correction = front + detached - 0.0048 * link

    # Convert a neutral-fraction increment to a bounded log-odds increment.
    # A common log-odds shift restores the target mass under the local caps.
    ratio = np.divide(raw, upper, out=np.zeros_like(raw), where=upper > 0)
    logits = logit(np.clip(ratio, 1e-10, 1 - 1e-10))
    response = np.maximum(raw * (1 - ratio), 0.035)
    shift = np.clip(correction / response, -0.65, 0.65)
    shift *= np.exp(-(((raw - 0.9) / 0.05) ** 2))
    return _capped_odds(logits + shift, upper, c, mass)
