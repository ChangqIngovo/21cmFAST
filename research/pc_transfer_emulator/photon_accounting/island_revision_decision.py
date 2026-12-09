"""Select an island model on validation and apply the same criteria to blind data."""

from math import inf

CANDIDATES = ("angular_context", "patch_model", "bounded_front")


def compare(metrics: dict, candidate: str, baseline: str) -> dict:
    """Compare recovered stable objects and false islands on identical fields.

    The old control, the frozen model and any explicitly included legacy refit
    all constrain the comparison. Counts are pooled across fields; peak power
    errors are the largest across fields and primary shells.
    """
    model = metrics[candidate]
    controls = dict.fromkeys(
        (
            "frozen",
            baseline,
            *(k for k in metrics if k not in CANDIDATES and k != candidate),
        )
    )
    deltas = {}
    for name in controls:
        old = metrics[name]
        if model["stable_total"] != old["stable_total"]:
            raise ValueError("Stable-island cohorts differ across the comparison")
        deltas[name] = {
            "additional_recovered": model["stable_recovered"] - old["stable_recovered"],
            "additional_false": model["false_islands"] - old["false_islands"],
        }
    recovered = min(v["additional_recovered"] for v in deltas.values())
    false = max(v["additional_false"] for v in deltas.values())
    improved = (
        model["stable_total"] > 0
        and recovered >= 0
        and false <= 0
        and (
            deltas[baseline]["additional_recovered"] > 0
            or deltas[baseline]["additional_false"] < 0
        )
    )
    errors = (model["max_raw_power_error"], model["max_normalized_power_error"])
    power = all(e is not None and 0 <= e <= 0.05 for e in errors)
    grid = all(
        model[k] is not None and model[k] >= 0.95 for k in ("precision", "recall")
    )
    numeric = bool(model["valid_budget"] and grid and power)
    return {
        "controls": deltas,
        "morphology_improved": improved,
        "power_pass_5pct": power,
        "numeric_pass": numeric,
        "promotion_passed": improved and numeric,
    }


def choose(metrics: dict, baseline: str) -> str:
    """Lock one research candidate before opening the blind set.

    In order, prefer budget closure, full promotion, morphological improvement,
    smallest shortfall in recovered stable islands, fewest excess false objects,
    and higher stable recovery. Remaining ties use false predictions, peak
    power error, then MAE. Fixed candidate order breaks an exact tie.
    """

    def rank(name: str) -> tuple:
        m = metrics[name]
        decision = compare(metrics, name, baseline)
        d = decision["controls"].values()
        shortfall = max(0, -min(v["additional_recovered"] for v in d))
        excess = max(0, max(v["additional_false"] for v in d))
        peak = max(
            (m[k] if m[k] is not None else inf)
            for k in ("max_raw_power_error", "max_normalized_power_error")
        )
        return (
            bool(m["valid_budget"]),
            decision["promotion_passed"],
            decision["morphology_improved"],
            -shortfall,
            -excess,
            m["stable_recovered"],
            -m["false_islands"],
            -peak,
            -m["mae"],
        )

    return max(CANDIDATES, key=rank)
