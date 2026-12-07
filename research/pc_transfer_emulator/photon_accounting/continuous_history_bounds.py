"""Sharp neutral-volume bounds for any closed allocation with a prescribed hydrogen inventory."""

import numpy as np


def occupied_volume(cumulative, mass, side):
    """Fill sorted equal-volume cells fractionally. Include free cells for the upper bound."""
    k = int(np.searchsorted(cumulative, mass, side=side))
    if k == len(cumulative):
        return 1.0
    previous = cumulative[k - 1] if k else 0.0
    weight = cumulative[k] - previous
    return (
        (k + (mass - previous) / weight) / len(cumulative)
        if weight > 0
        else k / len(cumulative)
    )


def feasible_interval(ascending, descending, emitted_per_atom):
    # At fixed neutral mass, filling the densest cells first minimizes neutral volume.
    if ascending[-1] <= 0 or descending[-1] <= 0:
        raise ValueError("The box must contain hydrogen")
    fraction = np.clip(1.0 - emitted_per_atom, 0.0, 1.0)
    return (
        occupied_volume(descending, fraction * descending[-1], "left"),
        occupied_volume(ascending, fraction * ascending[-1], "right"),
    )


def attainment(rows, pairs):
    """Separate exact saturation constraints from bounds using regenerated density and Gadi budgets."""
    excess = [
        max(
            r["archived_budget_volume_lower"] - r["finite_xV"],
            r["finite_xV"] - r["archived_budget_volume_upper"],
            0.0,
        )
        for r in rows
    ]
    sat = [
        r for r in rows if r["archive_emitted_per_H"] >= 1.0 and r["finite_xV"] > 0.0
    ]
    result = dict(
        box_saturated_with_nonzero_finite_volume=len(sat),
        box_saturated_with_finite_volume_at_least_1pp=sum(
            r["finite_xV"] >= 0.01 for r in sat
        ),
        max_finite_volume_at_saturation=max((r["finite_xV"] for r in sat), default=0.0),
        finite_volume_outside_interval_by_1pp=sum(e >= 0.01 for e in excess),
        below_saturation_outside_by_1pp=sum(
            e >= 0.01 and r["archive_emitted_per_H"] < 1.0 for r, e in zip(rows, excess)
        ),
        largest_unsaturated_volume_excess=None,
        pairs_by_arm={},
    )
    unsaturated = [
        (e, r) for e, r in zip(excess, rows) if r["archive_emitted_per_H"] < 1.0
    ]
    if unsaturated:
        e, r = max(unsaturated, key=lambda pair: pair[0])
        result["largest_unsaturated_volume_excess"] = dict(
            excess=e,
            **{
                key: r[key]
                for key in (
                    "seed",
                    "z",
                    "case",
                    "archive_emitted_per_H",
                    "finite_xV",
                    "archived_budget_volume_lower",
                    "archived_budget_volume_upper",
                )
            },
        )
    for arm in ("original", "matched"):
        sample = [p for p in pairs if p["arm"] == arm]
        saturated = [p for p in sample if p["both_saturated"]]
        result["pairs_by_arm"][arm] = dict(
            count=len(sample),
            both_saturated=len(saturated),
            both_saturated_finite_nonzero=sum(p["finite_xV"] != 0 for p in saturated),
            both_saturated_finite_at_least_1pp=sum(
                abs(p["finite_xV"]) >= 0.01 for p in saturated
            ),
            finite_contrasts_outside_interval_by_1pp=sum(
                max(p["lower"] - p["finite_xV"], p["finite_xV"] - p["upper"]) >= 0.01
                for p in sample
            ),
        )
    return result
