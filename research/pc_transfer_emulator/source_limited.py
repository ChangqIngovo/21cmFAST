"""Direct local photon counting in the optically thick, source-limited regime."""
from functools import lru_cache
import math

import numpy as np

from research.pc_analytic_emulator.late_candidate import OPACITY_PREFACTOR
from research.pc_analytic_emulator.late_validation import LEDGER_TOL
from research.pc_matched.rt import directions


@lru_cache(maxsize=1)
def _shortest_origin_chord():
    vectors, _ = directions(96)
    return .5 / np.max(abs(vectors))


def predict(source, capacity, z, *, box_len=256.):
    """Return (native-only xHI, reserve) or None when photons can leave their source cells.

    For a first chord with opacity coefficient k, neutral atoms h and incident dose p,
    exp(k*(p - absorbed)) = 1 + (exp(k*p) - 1)*exp(-k*h). This bounds the outgoing
    fraction by exp(-k*(h-p)). For the campaign's 96 directions, all initial face
    crossings precede all second crossings. When c-s is positive, it lower-bounds h-p
    during the origin crossings in every batch, provided the preceding batch retired
    its radiation there. At optical depth >=40 the possible outgoing fraction is
    below 4.3e-18, well inside the reference's 1e-7 batch-retirement threshold.
    """
    s, c = (np.asarray(a, dtype=np.float64) for a in (source, capacity))
    if (s.ndim != 3 or s.shape != c.shape or len(set(c.shape)) != 1 or not c.size
            or not np.isfinite(s).all() or not np.isfinite(c).all() or c.min() <= 0 or s.min() < 0
            or not math.isfinite(z) or z < 0 or not math.isfinite(box_len) or box_len <= 0):
        raise ValueError("Expected physical photon counts, capacities and coeval geometry")
    photons = np.sum(s, dtype=np.longdouble)
    if photons == 0.:
        return np.ones_like(c), 0.
    min_depth = (OPACITY_PREFACTOR*(1.+z)**2*(box_len/len(c))
                 * _shortest_origin_chord()*float(np.min(c-s)))
    if min_depth < 40.:
        return None
    field = 1. - s/c
    # Extremely small emission can be unrepresentable by 1-xHI in float64.
    absorbed = np.sum(np.multiply(1.-field, c, dtype=np.longdouble))
    if abs(photons-absorbed) > LEDGER_TOL*photons:
        return None
    return field, 0.
