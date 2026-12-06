"""Finite-reach learned interaction with separately audited absorbed, escaped and unprocessed photons."""
import hashlib
import json
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.fesc_validation.protocol import MODEL_SHA256
from research.pc_transfer_emulator.opacity_network import hybrid


def solve_frozen(source, capacity, *, redshift, box_len, threads, model_path, expected_sha256=MODEL_SHA256):
    """Read the surviving neutral inventory directly. Counts use native mean-cell units."""
    raw_model = Path(model_path).read_bytes()
    model_sha = hashlib.sha256(raw_model).hexdigest()
    if model_sha != expected_sha256:
        raise ValueError(f"Unexpected finite opacity checkpoint {model_sha}")
    y, reserve, audit = hybrid.predict(json.loads(raw_model), source, capacity, redshift, box=box_len,
                                       threads=threads, finite_readout=True)
    if not np.isfinite(y).all() or np.any((y < 0.) | (y > 1.)):
        raise ValueError("Invalid transported neutral fraction")

    # Independently recount the grid actually returned, including the two
    # finite transport counters. No subtraction of extensive totals sets y.
    photons = np.sum(source, dtype=np.longdouble)
    c = np.asarray(capacity, dtype=np.longdouble)
    absorbed = np.sum(c * (1 - np.asarray(y, dtype=np.longdouble)))
    neutral = np.sum(c * y)
    escaped, pending = np.longdouble(audit["escaped"]), np.longdouble(audit["unprocessed"])
    residual = (photons - absorbed - escaped - pending) / (photons or 1.)
    if (not np.isfinite(residual) or abs(residual) > 1.e-10
            or abs(escaped + pending - reserve) > 8*np.finfo(float).eps * max(1., photons)):
        raise ValueError(f"Finite learned photon ledger fails on the returned grid: {residual}")
    return y, dict(audit, absorbed=float(absorbed), emitted=float(photons), total_capacity=float(c.sum()),
                   neutral_atoms=float(neutral), relative_ledger=float(abs(residual)),
                   model_sha256=model_sha)
