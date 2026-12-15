"""Separate the effect of Eulerian gas replacement from native C²-Ray chemistry."""

import math

import numpy as np

_SPECIES = ("HII", "HeII", "HeIII")
_COUNTERS = ("dh0", "dhe0", "dhe2", "total_ion")


def _total(values):
    total = float(np.sum(values, dtype=np.longdouble))
    if not math.isfinite(total):
        raise ValueError("Non-finite density budget")
    return total


def _stats(series):
    peak = max(range(len(series)), key=lambda i: abs(series[i]))
    return {
        "signed_pp": math.fsum(series),
        "sum_abs_pp": math.fsum(map(abs, series)),
        "peak_abs_pp": abs(series[peak]),
        "peak_step": peak + 1,
    }


def _native_difference(meta, row, y, initial_total):
    # photonstatistics.f90 counts lost HI, lost HeI and gained HeIII *after*
    # gas replacement. A HeI -> HeIII conversion contributes two ionizations.
    result = {
        "dh0": (1 - y) * row["HII"]["chemistry_pp"],
        "dhe0": y * (row["HeII"]["chemistry_pp"] + row["HeIII"]["chemistry_pp"]),
        "dhe2": y * row["HeIII"]["chemistry_pp"],
    }
    result["total_ion"] = math.fsum(result.values())
    return {
        key: value - _total(meta["native_" + key] / initial_total * 100)
        for key, value in result.items()
    }


def density_budget(state, manifest):
    """Measure Δ(mx) = Δm x_old + m_new Δx at each native step.

    Each cell has m proper H+He nuclei. The fixed elemental abundance cancels
    when normalizing ion counts by the initial inventory of their element.
    Initial gas uses the first frame, with cosmological dilution removed by
    the proper cell volume. This identity audits state changes only.
    """
    n, fields, metadata = state["dimension"], state["fields"], state["steps"]
    count = len(metadata)
    shape = (count, n, n, n)
    if (
        not count
        or n < 1
        or n != manifest["dimension"]
        or count != manifest["step_count"]
        or any(
            fields[k].shape != shape
            for k in ("density_total_cm3", "xHII", "xHeII", "xHeIII")
        )
    ):
        raise ValueError("Inconsistent density budget geometry or step count")
    total = float(manifest["initial_total_nuclei"])
    y = float(manifest["helium_number_fraction"])
    old = np.asarray(manifest["initial"][3:6], dtype=float)
    if (
        not math.isfinite(total)
        or total <= 0
        or not 0 < y < 1
        or old.size != 3
        or not np.isfinite(old).all()
        or min(old) < 0
        or old[0] > 1
        or sum(old[1:]) > 1
    ):
        raise ValueError("Invalid initial gas or ion fractions")
    present = {"native_" + key in meta for key in _COUNTERS for meta in metadata}
    if len(present) != 1:
        raise ValueError("Incomplete native ion counters")
    native = True in present

    previous = None
    rows = []
    for i, meta in enumerate(metadata):
        size = float(meta["proper_box_cm"]) / n
        density = fields["density_total_cm3"][i]
        current = [fields["x" + key][i] for key in _SPECIES]
        if not math.isfinite(size) or size <= 0 or not (density > 0).all():
            raise ValueError("Invalid density or box length")
        if (
            any(not ((x >= -1e-10) & (x <= 1 + 1e-10)).all() for x in current)
            or (current[1] + current[2] > 1 + 1e-10).any()
        ):
            raise ValueError("Invalid ion fractions")
        mass = np.asarray(density, dtype=np.float64) * (size**3 / total * 100)
        drift = _total(mass) - 100
        if previous is None:
            if abs(drift) > 2e-10:
                raise ValueError("First frame disagrees with initial gas inventory")
            previous = mass
        delta = mass - previous
        row = {"step": i + 1, "gas_drift_pp": drift, "gas_change_pp": _total(delta)}
        for key, before, after in zip(_SPECIES, old, current, strict=True):
            replacement = _total(delta * before)
            chemistry = _total(mass * (after - before))
            net = _total(mass * after - previous * before)
            row[key] = {
                "density_pp": replacement,
                "chemistry_pp": chemistry,
                "net_pp": net,
                "closure_pp": net - replacement - chemistry,
            }
        row["native_difference_pp"] = (
            _native_difference(meta, row, y, total) if native else None
        )
        rows.append(row)
        previous, old = mass, current

    summary = {
        "gas": {
            "final_drift_pp": rows[-1]["gas_drift_pp"],
            "max_abs_drift_pp": max(abs(r["gas_drift_pp"]) for r in rows),
            "sum_abs_change_pp": math.fsum(abs(r["gas_change_pp"]) for r in rows),
        },
        "max_abs_native_difference_pp": {
            k: max(abs(r["native_difference_pp"][k]) for r in rows) for k in _COUNTERS
        }
        if native
        else None,
    }
    for key in _SPECIES:
        summary[key] = {
            name: _stats([r[key][name + "_pp"] for r in rows])
            for name in ("density", "chemistry", "net")
        }
        summary[key]["max_abs_closure_pp"] = max(
            abs(r[key]["closure_pp"]) for r in rows
        )
    return {
        "normalization": "Ions in pp of initial H or He nuclei. Gas and reconstructed minus native counters in pp of initial H+He nuclei. Absolute sums use global changes per step.",
        "steps": rows,
        "summary": summary,
    }
