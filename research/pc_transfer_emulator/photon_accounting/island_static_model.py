"""A fixed spatial encoder and two calibrated readouts for 96 directions, one box."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit, logit

from research.pc_analytic_emulator.late_candidate import local_bound

from . import island_exposure_numpy as neural
from . import island_static
from .island_front_model import _capped_odds

SCHEMA = "static-onset-28-v1"
COLUMNS = 28


@dataclass
class Field:
    """Inference features, with no teacher state."""

    features: np.ndarray
    ids: np.ndarray
    base: np.ndarray
    upper: np.ndarray
    density: np.ndarray
    energy: float
    reserve: float
    history: np.ndarray

    def training_row(self, target: np.ndarray) -> tuple:
        """Pack only potentially active cells, in native flat index order."""
        if target.shape != self.base.shape:
            raise ValueError("Wrong target geometry")
        u, x, d, y = [
            q.ravel()[self.ids] for q in (self.upper, self.base, self.density, target)
        ]
        return self.features, u, x, u, d, y


def prepare(
    source: np.ndarray,
    capacity: np.ndarray,
    encoded: tuple,
    *,
    redshift: float,
    box_len: float,
) -> Field:
    """Make 20 local and eight neighborhood features from the predicted onsets."""
    t, m, hist = encoded
    c = np.asarray(capacity, dtype=float)
    p = np.asarray(source, dtype=float) / c.mean()
    d = c / c.mean()
    if (
        not np.isfinite([redshift, box_len]).all()
        or redshift < 0
        or box_len <= 0
        or t.shape != c.shape
        or m.shape != (8, *c.shape)
    ):
        raise ValueError("Bad redshift, box or descriptor shape")
    u = local_bound(p, d, redshift, box_len)
    x = np.clip(1 - (p + m[0]) / d, 0, u)
    ids = np.flatnonzero(((t > 0.93) | (x > 0)) & (u > 1e-5))

    def at(a: np.ndarray) -> np.ndarray:
        return a.ravel()[ids].astype(np.float32)

    a, b, v, g = map(at, (p, d, u, x))
    f, near, direct, square = map(at, (m[0], m[4], m[5], m[6]))
    incoming = f / b
    ratio = a / b
    rms = np.sqrt(square) / b
    r = (1 - ratio - incoming).clip(-2, 1)
    # Exclude derivative, escape and distant environment features that drift
    # substantially between the small training boxes and the full field.
    cols = [
        np.log(b),
        np.log1p(a),
        ratio,
        v,
        g,
        r,
        incoming,
        near / b,
        direct / b,
        rms,
        near / (f + 0.0001),
        direct / (f + 0.0001),
        rms / (incoming + 0.0001),
        np.sqrt(g),
        np.sqrt(np.maximum(0, 1 - g)),
        np.tanh(r * 10),
        np.log1p(50 * incoming),
        np.log1p(50 * rms),
        g / (v + 0.001),
        np.sqrt(np.maximum(0, v - g)),
    ]

    def smooth(q: np.ndarray) -> np.ndarray:
        return at(gaussian_filter(q.astype(np.float32, copy=False), 1.0, mode="wrap"))

    z = smooth(x)
    total = smooth(d)
    src = smooth(p)
    cols.extend(
        [
            z,
            np.sqrt(np.maximum(0, smooth(x * x) - z * z)),
            np.log(total),
            np.log1p(src),
            src / total,
            smooth(x * d) / total,
            smooth(np.maximum(p - d, 0)) / total,
            smooth(m[0]) / total,
        ]
    )
    return Field(
        np.column_stack(cols).astype("f", copy=False),
        ids,
        x,
        u,
        d,
        float(p.mean()),
        float(m[7].mean(dtype=float)),
        hist,
    )


def with_neighbors(field: Field) -> Field:
    """Add statistics of the six adjacent static neutral fractions and total yield."""
    x = field.base

    def at(a: np.ndarray) -> np.ndarray:
        return a.ravel()[field.ids].astype(np.float32)

    faces = np.stack([at(np.roll(x, j, axis=i)) for i in range(3) for j in (-1, 1)])
    top = faces.max(0)
    near = np.sort(faces, axis=0)
    v = at(x)
    extra = [
        top,
        near[-2],
        near[0],
        faces.mean(0),
        faces.std(0),
        v - top,
        np.tanh(10 * (top - 0.9)),
        np.tanh(10 * (v - 0.9)),
        np.full_like(v, field.energy),
    ]
    return replace(field, features=np.column_stack([field.features, *extra]))


def fit_neighbors(rows: list, *, steps: int = 4000) -> dict:
    """Fit the 37-input correction, retaining the original 28-input inventory."""
    return neural.fit(rows, steps=steps, columns=COLUMNS + 9, smooth=0.0025, factor=1.0)


def residual(head: dict, field: Field) -> np.ndarray:
    """Apply the trained residual without using a reference mean or mass."""
    w = [np.asarray(v, dtype="f") for v in head["weights"]]
    raw = field.base.copy(order="C")
    for start in range(0, len(field.ids), 65536):
        rows = slice(start, start + 65536)
        ix = field.ids[rows]
        h = ((field.features[rows] - head["center"]) / head["std"]).astype("f")
        for j in (0, 2):
            h = h @ w[j] + w[j + 1]
            h *= expit(h)
        x = raw.ravel()[ix]
        scale = 0.006 + 0.044 * np.sqrt(np.maximum(0, 4 * x * (1 - x)))
        raw.ravel()[ix] = np.clip(
            x + scale * (h @ w[4] + w[5]).ravel(), 0, field.upper.ravel()[ix]
        )
    return raw


def project(field: Field, raw: np.ndarray, inventory: float) -> tuple[np.ndarray, dict]:
    """Use the reserve estimate to fix neutral mass within the per-cell bounds."""
    d = field.density
    u = field.upper
    e = field.energy
    limit = float(np.mean(u * d))
    target = float(np.clip(1 - e + inventory, max(0.0, 1 - e), limit))
    reserve = max(0.0, e - 1 + target)
    logits = logit((raw / np.maximum(u, 1.0e-20)).clip(1.0e-12, 1 - 1.0e-12))
    pred = _capped_odds(logits, u, d, target)
    gap = abs(e - ((1 - pred) * d).mean() - reserve)
    if not np.isfinite(pred).all() or not np.isfinite(gap):
        raise ValueError("Non-finite neutral forecast")
    return pred, {
        "reserve": reserve,
        "proposal_reserve": float(inventory),
        "mass": target,
        "relative_photon_residual": float(gap / e) if e else float(gap),
        "unprojected_defect": float(np.mean(field.base * d) + e - 1 - field.reserve),
        "layers": len(field.history),
        "onset_stopped": bool(field.history[-1] < 2.0e-7),
        "last_change": float(field.history[-1]),
    }


def fit(rows: list, *, steps: int = 3000) -> dict:
    """Learn separate near-threshold spatial and near-quadratic inventory corrections."""
    samples = list(rows)
    return {
        "schema": SCHEMA,
        "steps": steps,
        "spatial": neural.fit(
            samples, columns=COLUMNS, factor=1.0, smooth=0.0025, steps=steps
        ),
        "inventory": neural.fit(
            samples, columns=COLUMNS, factor=0.0, smooth=0.04, steps=steps
        ),
    }


def decode(
    model: dict, field: Field, *, neighbors: bool = False
) -> tuple[np.ndarray, dict]:
    """Reconcile the compact or optional neighbor head with the inventory readout."""
    if model.get("schema") != SCHEMA:
        raise ValueError("Unexpected static model")
    if field.energy == 0:
        return project(field, field.base, 0.0)
    inv = residual(model["inventory"], field)
    inventory = field.reserve + np.mean((inv - field.base) * field.density)
    raw = (
        residual(model["neighbors"], with_neighbors(field))
        if neighbors
        else residual(model["spatial"], field)
    )
    return project(field, raw, inventory)


def predict(
    model: dict,
    source: np.ndarray,
    capacity: np.ndarray,
    *,
    redshift: float,
    box_len: float,
    threads: int = 1,
    neighbors: bool = False,
) -> tuple[np.ndarray, dict]:
    """Estimate a single 96-direction, one-period field from source and capacity.

    Parameters
    ----------
    model : dict
        Frozen readouts from the 1L replication.
    source, capacity : ndarray
        Co-registered photon and hydrogen counts.
    redshift, box_len : float
        Coeval redshift and box side in cMpc.
    threads : int
        Available threads. One field uses at most 16.
    neighbors : bool
        Use the 37-input spatial readout instead of the 28-input readout.

    Returns
    -------
    tuple
        Neutral fraction and the inventory, convergence and ledger diagnostics.
    """
    encoded = island_static.encode(source, capacity, threads=threads)
    return decode(
        model,
        prepare(source, capacity, encoded, redshift=redshift, box_len=box_len),
        neighbors=neighbors,
    )


def predict_sequence(
    model: dict,
    source: np.ndarray,
    capacity: np.ndarray,
    factors: list[float],
    *,
    redshift: float,
    box_len: float,
    threads: int = 1,
    neighbors: bool = False,
) -> list:
    """Forecast an ordered emission sweep for one fixed source distribution.

    Each amplitude has an independent static forecast. A forward projection
    keeps every cell below its preceding neutral fraction, and keeps the
    cumulative reserve nondecreasing. It depends on the supplied amplitudes.
    Use only for increasing emission on a fixed grid at fixed redshift.
    """
    values = np.asarray(factors, dtype=float)
    if (
        values.ndim != 1
        or values.size == 0
        or not np.isfinite(values).all()
        or values[0] < 0
        or np.any(np.diff(values) <= 0)
    ):
        raise ValueError("Expected strictly increasing nonnegative emission factors")
    previous = None
    reserve = 0.0
    result = []
    for scale in values:
        s = np.asarray(source) * scale
        field = prepare(
            s,
            capacity,
            island_static.encode(s, capacity, threads=threads),
            redshift=redshift,
            box_len=box_len,
        )
        raw, audit = decode(model, field, neighbors=neighbors)
        if previous is not None:
            cap = np.minimum(field.upper, previous)
            lower = 1.0 - field.energy + reserve
            if lower > float(np.mean(cap * field.density)) + 1.0e-12:
                raise ValueError("Incompatible emission bounds")
            bounded = replace(field, upper=cap)
            x, receipt = project(bounded, raw, max(reserve, audit["reserve"]))
            receipt["max_order_adjustment"] = float(np.max(abs(x - raw)))
        else:
            x, receipt = raw, audit
            receipt["max_order_adjustment"] = 0.0
        previous = x
        reserve = receipt["reserve"]
        result.append((x, receipt))
    return result
