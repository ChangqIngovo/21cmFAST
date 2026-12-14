"""Direct neural control for the 8L small boxes at z=6.5, 2 cMpc per cell.

The MLP uses only local photon and hydrogen counts and their periodic
Gaussian averages. Every grid enters training. A constant 0.5 offset in
the shared SiLU readout makes it an affine output layer with no predictive
baseline. The only use of local absorption is as a final upper bound. A
single training-set reserve fraction sets the mass for the odds projection.
There is no activation solver, directional transport or onset convergence test.
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import logit

from research.pc_analytic_emulator.late_candidate import local_bound

from . import island_ordered as ordered
from . import island_static_model as network
from .island_front_model import _capped_odds

SCHEMA = "direct-gaussian-8L-v1"


def _field(source: np.ndarray, capacity: np.ndarray) -> network.Field:
    if any(np.asarray(a).dtype.kind not in "iuf" for a in (source, capacity)):
        raise ValueError("Expected real photon and hydrogen counts")
    s, c = (np.asarray(a, dtype=float) for a in (source, capacity))
    if (
        c.ndim != 3
        or not c.size
        or len(set(c.shape)) != 1
        or s.shape != c.shape
        or not np.isfinite(s).all()
        or not np.isfinite(c).all()
        or np.any(s < 0)
        or np.any(c <= 0)
    ):
        raise ValueError("Expected registered photon and positive capacity cubes")
    p, d = s / c.mean(), c / c.mean()
    e = float(p.mean())
    cols = [np.full_like(p, e)]
    for width in (0, 0.55, 1, 2, 4, 8):
        a, b = (gaussian_filter(q, width, mode="wrap") if width else q for q in (p, d))
        cols.extend([np.log(b), np.log1p(a), np.log1p(20 * a / b), np.arcsinh(a - b)])
    return network.Field(
        features=np.column_stack([v.ravel() for v in cols]).astype("f"),
        ids=np.arange(c.size),
        base=np.full_like(d, 0.5),
        upper=np.ones_like(d),
        density=d,
        energy=e,
        reserve=0.0,
        history=np.empty(0),
    )


def fit(samples: list, *, steps: int = 1800) -> dict:
    """Fit a two-hidden-layer neural map and a scalar photon reserve.

    Parameters
    ----------
    samples : list
        Training triples of source photons, capacity and teacher xHI.
    steps : int
        Number of AdamW updates for the neural map.

    Returns
    -------
    dict
        JSON-compatible weights and average unabsorbed fraction after
        subtracting the unavoidable excess for yields above one photon per H.
    """
    if not samples or type(steps) is not int or steps < 1:
        raise ValueError("Need training triples and a positive step count")
    rows, fractions = [], []
    for s, c, y in samples:
        f = _field(s, c)
        y = np.asarray(y)
        if (
            y.dtype.kind not in "iuf"
            or y.shape != f.base.shape
            or not np.isfinite(y).all()
            or np.any((y < 0) | (y > 1))
        ):
            raise ValueError("Invalid neutral training target")
        rows.append(f.training_row(y))
        if f.energy > 0:
            absorbed = float(np.mean((1 - y) * f.density))
            fractions.append(np.clip(1 - absorbed / min(f.energy, 1.0), 0, 1))
    return {
        "schema": SCHEMA,
        "steps": steps,
        "reserve_fraction": float(np.mean(fractions)) if fractions else 0.0,
        "net": network.neural.fit(
            rows, columns=rows[0][0].shape[1], steps=steps, smooth=0.01, factor=2.0
        ),
    }


def predict(
    head: dict,
    source: np.ndarray,
    capacity: np.ndarray,
    *,
    redshift: float = 6.5,
    box_len: float | None = None,
) -> tuple:
    """Forecast bounded xHI with an independent photon ledger.

    Parameters
    ----------
    head : dict
        Frozen result of fit on training triples.
    source, capacity : ndarray
        Co-registered periodic cubes of photon and hydrogen counts.
    redshift, box_len : float
        Redshift and side length in cMpc for the local absorption bound.
        The default side gives 2 cMpc cells. The learned weights stay fixed.

    Returns
    -------
    tuple
        Neutral fraction and diagnostics. The shared assessment's onset
        gate remains false because no iterative onset was computed.
    """
    if head.get("schema") != SCHEMA or not 0 <= head["reserve_fraction"] <= 1:
        raise ValueError("Invalid direct neural model")
    ordered._check_coeval(redshift, box_len)
    f = _field(source, capacity)
    raw = network.residual(head["net"], f)
    d, e = f.density, f.energy
    side = 2 * len(d) if box_len is None else float(box_len)
    upper = local_bound(np.asarray(source), np.asarray(capacity), float(redshift), side)
    # Clamp the training-only proposal to the feasible neutral mass interval.
    proposed = max(e - 1, 0.0) + min(e, 1.0) * head["reserve_fraction"]
    mass = min(max(1 - e + proposed, 0.0), float(np.mean(upper * d)))
    odds = logit((raw / np.maximum(upper, 1e-20)).clip(1e-12, 1 - 1e-12))
    x = _capped_odds(odds, upper, d, mass) if e else np.ones_like(d)
    reserve = max(0.0, mass + e - 1) if e else 0.0
    gap = abs(e - np.mean((1 - x) * d) - reserve)
    if not np.isfinite(gap):
        raise ValueError("Non-finite direct prediction")
    return x, {
        "reserve": reserve,
        "proposal_reserve": proposed,
        "inventory_source": "training_excess_fraction",
        "relative_photon_residual": float(gap / e) if e else float(gap),
        "mass": mass,
        "layers": 0,
        "last_change": None,
        "onset_applicable": False,
        "onset_stopped": False,
    }
