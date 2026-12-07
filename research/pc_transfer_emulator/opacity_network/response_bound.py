"""Check the uniform one-collision error for a trained finite-opacity ReLU response."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def audit(model):
    if model.get("schema") != "finite-opacity-relu-1":
        raise ValueError("Expected a finite-opacity ReLU model")
    knots = np.asarray(model["knots"], dtype=float)
    coef = np.asarray(model["coefficients"], dtype=float)
    if (knots.shape != (15,) or not np.array_equal(knots, np.arange(1, 16)/16.)
            or coef.shape != (17,) or not np.isfinite(coef).all()):
        raise ValueError("Expected 15 standard knots and 17 fitted coefficients")
    t = np.r_[0., knots, 1.]
    basis = np.column_stack((np.ones_like(t), t, np.maximum(t[:, None] - knots, 0.)))
    f = basis @ coef
    h = np.diff(t)
    g = np.full(t.shape, 0.5)
    g[1:] = (t[1:] - np.log1p(t[1:])) / t[1:]**2
    node_error = f - g

    # g(t) = int_0^1 x/(1+t*x) dx is convex, with 0 <= g''(t) <= 1/2.
    # Therefore on [t_i,t_{i+1}], min node error <= F-g <=
    # max node error + h_i^2/16. Since k*a_exact >= -ln(1-t^2) >= t^2,
    # the uniform bound on |F-g| also bounds the relative collision error.
    relative = max(-node_error.min(), np.max(
        np.maximum(node_error[:-1], node_error[1:]) + h**2/16.))
    # On any knot interval, extrema of t - log(1+t) - t^2*F(t)
    # occur at its endpoints or roots of a quadratic after discarding t=0.
    candidates = []
    for i in range(len(h)):
        slope = (f[i+1] - f[i]) / h[i]
        intercept = f[i] - slope*t[i]
        roots = np.roots([3*slope, 2*intercept + 3*slope, 2*intercept - 1])
        points = [t[i], t[i+1]] + [r.real for r in roots
                                    if abs(r.imag) < 1.e-14 and t[i] < r.real < t[i+1]]
        for x in points:
            err = x - np.log1p(x) - x**2*(intercept + slope*x)
            candidates.append((abs(err), x))
    absolute, where = max(candidates)
    # Above the depth-gap cutoff, the unabsorbed fraction of the smaller
    # inventory is at most exp(-40), from log(1+t) <= t <= k*m*exp(-40).
    cutoff = math.exp(-40.)
    return dict(max_scaled_absolute_error=absolute, maximizer_t=where,
                conservative_relative_error=max(relative, cutoff/(1-cutoff)),
                cutoff_relative_bound=cutoff/(1-cutoff), knot_count=len(t),
                scope='one finite-opacity collision in exact arithmetic')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('model', type=Path, nargs='?', default=Path(__file__).with_name('model.json'))
    args = ap.parse_args()
    print(json.dumps(audit(json.loads(args.model.read_text())), indent=2))
