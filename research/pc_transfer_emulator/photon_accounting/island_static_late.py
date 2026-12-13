"""A separately trained readout for nearly ionized one-period fields."""

from dataclasses import replace

import numpy as np
from scipy.special import expit

from . import island_exposure_numpy as neural
from . import island_static as static
from . import island_static_model as network

SCHEMA = "static-late-31-v1"
# The first six examples reuse the regular training crops. Each extra
# example specifies its parent index and rescaled photon budget per H.
REUSE = (10, 12, 24, 25, 36, 37)
EXTRA = (
    (34, 1.14),
    (35, 1.14),
    (32, 1.20),
    (33, 1.20),
    (8, 1.23),
    (9, 1.23),
    (10, 1.28),
    (11, 1.28),
    (0, 1.33),
    (1, 1.33),
    (2, 1.36),
    (3, 1.36),
)


def augment(
    field: network.Field, source: np.ndarray, capacity: np.ndarray, encoded: tuple
) -> network.Field:
    """Add late onset, neutral mass and the last 1/32 exposure window."""
    t, m, _ = encoded
    d = field.density
    p = np.asarray(source, dtype=float) / np.mean(capacity, dtype=float)
    earlier = np.clip(1.0 - (31.0 / 32 * p + m[2]) / d, 0.0, 1.0)
    window = np.clip(earlier - field.base, 0.0, 1.0).ravel()[field.ids].astype("f")
    onset = ((t - 1) * 10).ravel()[field.ids].astype("f")
    log_mass = np.log(max((field.base * d).mean(), 1.0e-7))
    cols = np.column_stack(
        [field.features, window, onset, np.full_like(window, log_mass)]
    )
    return replace(field, features=cols)


def fit(samples: list, *, steps: int = 2200) -> dict:
    """Train two constant-scale residual heads on the sparse active subset."""
    rows = []
    for f, y in samples:
        features, u, x, _, d, truth = f.training_row(y)
        # With the shared trainer, a fixed reference of 0.5 gives scale 0.05.
        # Halving the target difference then gives a constant 0.10 xHI scale
        # even in cells where the static estimate is already zero.
        rows.append((features, u, np.full_like(x, 0.5), u, d, (truth - x) * 0.5 + 0.5))
    return {
        "schema": SCHEMA,
        **{
            key: neural.fit(rows, columns=31, steps=steps, smooth=smooth, factor=0.0)
            for key, smooth in (("spatial", 0.003), ("inventory", 0.02))
        },
    }


def _residual(head: dict, field: network.Field) -> np.ndarray:
    x = field.base.copy(order="C")
    weights = [np.asarray(a, dtype="f") for a in head["weights"]]
    for pos in range(0, len(field.ids), 65536):
        region = slice(pos, pos + 65536)
        h = ((field.features[region] - head["center"]) / head["std"]).astype("f")
        for k in (0, 2):
            h = h @ weights[k] + weights[k + 1]
            h *= expit(h)
        x.ravel()[field.ids[region]] += 0.10 * (h @ weights[4] + weights[5]).ravel()
    return np.clip(x, 0.0, field.upper)


def decode(model: dict, field: network.Field) -> tuple:
    """Estimate unabsorbed photons independently before projecting spatial odds."""
    if model.get("schema") != SCHEMA or field.features.shape[1] != 31:
        raise ValueError("Expected a late model and 31 late descriptors")
    x = _residual(model["spatial"], field)
    reserve = field.reserve + np.mean(
        (_residual(model["inventory"], field) - field.base) * field.density
    )
    return network.project(field, x, reserve)


def predict(
    model: dict,
    source: np.ndarray,
    capacity: np.ndarray,
    *,
    redshift: float,
    box_len: float,
    threads: int = 1,
) -> tuple:
    """Forecast a late field with the 96-direction, one-period encoder."""
    encoded = static.encode(source, capacity, threads=threads)
    field = network.prepare(
        source, capacity, encoded, redshift=redshift, box_len=box_len
    )
    if field.energy <= 1.0:
        raise ValueError("Late calibration requires more than one photon per H")
    return decode(model, augment(field, source, capacity, encoded))
