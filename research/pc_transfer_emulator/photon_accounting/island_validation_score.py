"""Score frozen predictions after inference on native or synthetic coevals.

The caller checks the paired ICs, angular references and source inventories.
Teacher fields enter only here. A synthetic pair measures concentration response.
"""

from collections.abc import Iterable

import numpy as np

from . import island_cached_study as cached
from . import island_static_transfer as transfer
from . import island_topology_report as topology
from . import island_v3_study as study


def _coverage(power: dict) -> dict:
    """Keep zero-power equality checks separate from measured fractional errors."""
    bins = power["bins"]
    primary = [q for q in bins if q["primary"]]
    result = {}
    for prefix, shells in (("", bins), ("primary_", primary)):
        result[prefix + "shells"] = len(shells)
        for key in ("raw", "normalized"):
            defined = sum(q["signed_" + key] is not None for q in shells)
            result[prefix + key + "_defined"] = defined
        result[prefix + "applicable"] = result[prefix + "raw_defined"] > 0
    return result


def field(
    x: np.ndarray,
    audit: dict,
    source: np.ndarray,
    capacity: np.ndarray,
    coarse: np.ndarray,
    fine: np.ndarray,
    *,
    redshift: float,
    box_len: float,
    reference_unabsorbed: float | None = None,
) -> dict:
    """Apply the original coeval gates using the actual redshift and box length.

    The audit reserve is per hydrogen atom. The optional reference inventory
    is an absolute count of escaped plus pending photons. With no inventory,
    use the same balance estimate as the cached 8L studies.
    """
    redshift, box_len = float(redshift), float(box_len)
    if (
        not np.isfinite(redshift)
        or redshift < 0
        or not np.isfinite(box_len)
        or box_len <= 0
    ):
        raise ValueError("Invalid redshift or box length")
    if not isinstance(audit["onset_stopped"], (bool, np.bool_)):
        raise TypeError("Expected a boolean onset_stopped in the inference audit")
    reserve = float(audit["reserve"])
    if not np.isfinite(reserve):
        raise ValueError("Expected a finite reserve per H")
    audit = {**audit, "reserve": reserve, "onset_stopped": bool(audit["onset_stopped"])}
    c = np.asarray(capacity, dtype=np.float64)
    truth = np.asarray(fine, dtype=np.float64)
    atoms = float(c.sum(dtype=np.longdouble))
    emitted = float(np.sum(source, dtype=np.longdouble))
    absorbed = float(np.sum((1 - truth) * c, dtype=np.longdouble))
    inferred = reference_unabsorbed is None
    reference = (
        max(0.0, emitted - absorbed) if inferred else float(reference_unabsorbed)
    )
    row = study.assess(
        x,
        truth,
        coarse,
        source,
        c,
        redshift,
        box_len,
        {"predicted_unabsorbed": atoms * reserve},
        reference,
    )
    row["onset"] = audit
    row["gates"]["onset"] = audit["onset_stopped"]
    row["scientific_pass"] = all(row["gates"].values())
    summary = cached._summary(row)
    for name in ("power", "coarse_teacher_power"):
        row[name].update(_coverage(row[name]))
    islands = row["islands"]
    return {
        **{k: v for k, v in row.items() if k not in ("mask", "islands")},
        **summary,
        "dimension": len(c),
        "topology": topology._counts(summary),
        "islands": {
            k: v for k, v in islands.items() if k not in ("by_size", "by_exact_size")
        },
        "grid_errors": summary["grid"]["fp"] + summary["grid"]["fn"],
        "reference_reserve_inferred": inferred,
        "reference_relative_photon_residual": abs(emitted - absorbed - reference)
        / (emitted or atoms),
    }


def pair(falling: dict, rising: dict) -> dict:
    """Return rising minus falling in percentage points, keeping signs separate."""
    if any(falling[k] != rising[k] for k in ("dimension", "box_len", "redshift")):
        raise ValueError("The pair must use the same grid, box length and redshift")
    result = transfer._responses({"falling": falling, "rising": rising})
    passed = all(response["amplitude_pass"] for response in result.values())
    for response in result.values():
        prediction = response["prediction_pp"]
        response["prediction_sign_resolved"] = abs(prediction) >= 1.0
        response["sign_agrees"] = (
            response["reference_pp"] * prediction > 0
            if response["sign_resolved"] and response["prediction_sign_resolved"]
            else None
        )
    return {**result, "pair_pass": passed}


def aggregate(pairs: Iterable[dict]) -> dict:
    """Pool paired reports without replacing any per-field gate by a pooled rate."""
    entries = list(pairs)
    if not entries:
        raise ValueError("Expected at least one paired report")
    rows = []
    for entry in entries:
        arms = entry["fields"]
        if entry["response"] != pair(arms["falling"], arms["rising"]):
            raise ValueError("Response does not match the paired fields")
        rows.extend((arms["falling"], arms["rising"]))
    counts = {k: sum(r["topology"][k] for r in rows) for k in rows[0]["topology"]}
    signs = {}
    for prefix, key in (("volume", "mean_xhi"), ("mass", "mass_xhi")):
        agreed = [entry["response"][key]["sign_agrees"] for entry in entries]
        signs[prefix + "_sign_resolved_pairs"] = sum(a is not None for a in agreed)
        signs[prefix + "_sign_agree_pairs"] = sum(a is True for a in agreed)
    return {
        **cached._aggregate(entries),
        **signs,
        "pairs": len(entries),
        "max_mae": max(r["mae"] for r in rows),
        "max_abs_delta_xhi": max(r["worst_grid"]["abs_delta"] for r in rows),
        "topology": counts,
        "stable_total": counts["stable_total"],
        "stable_recovered": counts["stable_recovered"],
        "grid_errors": sum(r["grid_errors"] for r in rows),
        "absolute_errors_above_0p1": sum(r["absolute_errors_above_0p1"] for r in rows),
        "primary_applicable_fields": sum(
            r["power"]["primary_applicable"] for r in rows
        ),
        "power_applicable_fields": sum(r["power"]["applicable"] for r in rows),
        "stable_applicable_fields": sum(
            r["topology"]["stable_total"] > 0 for r in rows
        ),
    }
