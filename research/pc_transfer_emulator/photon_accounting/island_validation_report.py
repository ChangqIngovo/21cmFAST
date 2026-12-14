"""Publish one snapshot of paired validation results on a compute node.

The caller serializes writers. The JSON receipt is published last. Per-model
statistics describe only scored pairs. The campaign verdict additionally
requires every planned case, including the physical L256 panel.
"""

import csv
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory

from . import island_validation_history as history
from . import island_validation_score as score

CANDIDATE = "balanced_carryAllExpanded"


def _response_type(group):
    return "escape_fraction_slope" if group == "L256" else "synthetic_concentration"


def _columns(prefix, record):
    return {
        prefix + name: value
        for name, value in record.items()
        if not isinstance(value, dict | list)
    }


def _rows(work, plan, receipt):
    """Yield committed cases once, treating failed tasks separately from gate failures."""
    for case in plan["cases"]:
        path = work / "results" / f"{case}.json"
        if not path.is_file():
            receipt["missing"].append(case)
            if (work / "failures" / path.name).is_file():
                receipt["failed"].append(case)
            continue
        record = json.loads(path.read_text())
        if record["case"] != case or record["revision"] != plan["revision"]:
            raise ValueError(f"Mismatched case or revision in {path}")
        if CANDIDATE not in record["models"]:
            raise ValueError(f"Missing frozen candidate in {path}")
        for tests in record["metadata"].get("robustness", {}).values():
            receipt["fluence_tests"] += 1
            receipt["fluence_tests_passed"] += int(tests[CANDIDATE]["pass"])
        if "physical" in plan:
            expected = plan["physical"].get(case)
            meta = record["metadata"]
            actual = (
                [meta["seed"], meta["redshift"]] if record["group"] == "L256" else None
            )
            if expected != actual:
                raise ValueError(f"Physical pair does not match the plan in {path}")
        yield record


def _field_tables(emit, key, field):
    audit = field["onset"]
    timing = audit.get("timing", {})
    field.setdefault("seconds", audit.get("seconds"))
    emit(
        "timing",
        {
            **key,
            "seconds": field["seconds"],
            "setup_seconds": timing.get("setup_seconds"),
            "context_seconds": timing.get("context_seconds"),
            "graph_seconds": timing.get("graph_seconds"),
            "decode_seconds": timing.get("decode_seconds"),
            "all_modes_seconds": timing.get("all_modes_seconds"),
        },
    )
    for shell in field["power"].pop("bins"):
        emit("power", {**key, **shell})
    field.pop("coarse_teacher_power", None)
    for size in field["by_size"]:
        emit("topology", {**key, **size})
    emit(
        "fields",
        {
            **key,
            **_columns("", field),
            **_columns("gate_", field["gates"]),
            **_columns("grid_", field["grid"]),
            **_columns("topology_", field["topology"]),
            **_columns("power_", field["power"]),
            "max_abs_delta_xhi": field["worst_grid"]["abs_delta"],
            "worst_grid": ",".join(map(str, field["worst_grid"]["index"])),
            "onset_applicable": audit.get("onset_applicable"),
        },
    )


def _reference_tables(emit, case, references):
    for arm, info in references.items():
        if case["group"] == "L256":
            for name, audit in info.items():
                periods, order, doses = audit["settings"]
                emit(
                    "references",
                    {
                        **case,
                        "arm": arm,
                        "reference": name,
                        "periods": periods,
                        "directions": order,
                        "doses": doses,
                        "method": audit["method"],
                        "cached": audit["cached"],
                        "elapsed_seconds": audit.get("elapsed_seconds"),
                        "timing_scope": "readback"
                        if audit["cached"]
                        else "compute_and_read",
                        "escaped": audit["escaped"],
                        "pending": audit["pending"],
                        "reserve_per_H": audit["reserve_per_H"],
                        "relative_photon_residual": audit["relative_photon_residual"],
                        "field_sha256": audit["field_sha256"],
                        "path": audit["path"],
                    },
                )
        else:
            for name, ctrl in info["controls"].items():
                emit(
                    "synthetic_controls",
                    {
                        **case,
                        "arm": arm,
                        "control": name,
                        **_columns("reference_", info["reference"]),
                        **_columns("control_", ctrl),
                        **ctrl["relative_to_8L384_32"],
                    },
                )


def _collect(emit, rows, physical):
    groups, epochs = defaultdict(list), defaultdict(list)
    series = defaultdict(dict)
    for row in rows:
        group, meta = row["group"], row["metadata"]
        z = float(meta["redshift"])
        case = {
            "group": group,
            "case": row["case"],
            "response_type": _response_type(group),
            "seed_or_ic": meta["seed" if group == "L256" else "ic"],
            "redshift": z,
            "synthetic_yield": meta.get("yield"),
        }
        _reference_tables(emit, case, meta.get("references", {}))
        for arm, tests in meta.get("robustness", {}).items():
            for model, details in tests.items():
                emit("robustness", {**case, "arm": arm, "model": model, **details})
        for arm, controls in row.get("unpaired_controls", {}).items():
            for name, field in controls.items():
                key = {**case, "model": name, "arm": arm, "paired": False}
                _field_tables(emit, key, field)
        for model, result in row["models"].items():
            key = {**case, "model": model}
            response = result["response"]
            emit(
                "responses",
                {
                    **key,
                    **_columns("volume_", response["mean_xhi"]),
                    **_columns("mass_", response["mass_xhi"]),
                    "pair_pass": response["pair_pass"],
                },
            )
            for arm in ("falling", "rising"):
                field = result["fields"][arm]
                if field["redshift"] != z:
                    raise ValueError(f"Redshift mismatch in {row['case']}")
                if physical and group == "L256":
                    series[meta["seed"], arm, model][z] = history.snapshot(field)
                # Stream shell rows to disk and retain only compact scores.
                _field_tables(emit, {**key, "arm": arm, "paired": True}, field)
            groups[group, model].append(result)
            epochs[group, z, model].append(result)
    history.write(emit, physical, series)
    return groups, epochs


def _statistics(entries):
    stats = score.aggregate(entries)
    fields = [f for e in entries for f in e["fields"].values()]
    seconds = [f["seconds"] for f in fields if f["seconds"] is not None]
    stats["timed_fields"] = len(seconds)
    stats["median_seconds"] = median(seconds) if seconds else None
    stats["max_seconds"] = max(seconds, default=None)
    stats["mean_seconds"] = fmean(seconds) if seconds else None
    stats["primary_measured_passes"] = sum(
        f["primary_pass"] and f["power"]["primary_applicable"] for f in fields
    )
    stats["primary_fully_defined_fields"] = sum(
        p["primary_raw_defined"]
        == p["primary_normalized_defined"]
        == p["primary_shells"]
        > 0
        for p in (f["power"] for f in fields)
    )
    # Synthetic arms use the same amplitude checks on concentration differences.
    return {name.replace("slope", "response"): value for name, value in stats.items()}


def _summarize(emit, groups, epochs, receipt):
    for (group, model), entries in sorted(groups.items()):
        receipt["groups"].setdefault(group, {})[model] = _statistics(entries)
    for (group, z, model), entries in sorted(epochs.items(), reverse=True):
        stats = _statistics(entries)
        epoch = receipt["by_redshift"].setdefault(group, {}).setdefault(str(z), {})
        epoch[model] = stats
        emit(
            "by_redshift",
            {
                "group": group,
                "response_type": _response_type(group),
                "redshift": z,
                "model": model,
                **_columns("", stats),
                **_columns("gate_passes_", stats["gate_passes"]),
                **_columns("topology_", stats["topology"]),
            },
        )
    receipt["completed"] = receipt["expected"] - len(receipt["missing"])
    receipt["complete"] = not receipt["missing"]
    receipt["candidate_passed"] = (
        receipt["complete"]
        and "L256" in receipt["groups"]
        and all(g[CANDIDATE]["all_checks_passed"] for g in receipt["groups"].values())
    )
    receipt["all_required_checks_passed"] = (
        receipt["candidate_passed"]
        and receipt["fluence_tests_expected"] > 0
        and receipt["fluence_tests_passed"]
        == receipt["fluence_tests"]
        == receipt["fluence_tests_expected"]
    )


def _overview(receipt):
    def number(v, scale=1):
        return "-" if v is None else f"{v * scale:.5g}"

    yield (
        f"{receipt['completed']}/{receipt['expected']} cases, "
        f"{len(receipt['failed'])} execution failures, "
        f"complete={receipt['complete']} {CANDIDATE} field_and_pair_gates={receipt['candidate_passed']} "
        f"fluence_passed={receipt['fluence_tests_passed']}/{receipt['fluence_tests_expected']} "
        f"all_required_checks_passed={receipt['all_required_checks_passed']}"
    )
    yield "Available pairs only. L256 uses physical slope. Synthetic arms vary concentration."
    yield (
        "group model fields_ok responses_ok MAE min_P% min_R% stable missed false "
        "primary_defined primary_raw% primary_norm% all_raw% all_norm% reserve_ok "
        "max_ledger median_s"
    )
    for group, models in receipt["groups"].items():
        for model, s in models.items():
            yield " ".join(
                (
                    group,
                    model,
                    f"{s['passing_fields']}/{s['fields']}",
                    f"{s['passing_response_pairs']}/{s['pairs']}",
                    number(s["mean_mae"]),
                    number(s["min_precision"], 100),
                    number(s["min_recall"], 100),
                    f"{s['stable_recovered']}/{s['stable_total']}",
                    str(s["missed_islands"]),
                    str(s["false_islands"]),
                    f"{s['primary_fully_defined_fields']}/{s['fields']}",
                    number(s["primary_raw_max"], 100),
                    number(s["primary_normalized_max"], 100),
                    number(s["all_shell_raw_max"], 100),
                    number(s["all_shell_normalized_max"], 100),
                    f"{s['reserve_passes']}/{s['fields']}",
                    number(s["max_relative_photon_residual"]),
                    number(s["median_seconds"]),
                )
            )


def write(work: Path, plan: dict) -> None:
    """Write per-field and paired diagnostics plus a coverage-aware verdict.

    Parameters
    ----------
    work : Path
        Campaign directory with completed JSON results and failure markers.
    plan : dict
        Frozen revision and ordered case identifiers.
    """
    cases = plan["cases"]
    if not cases or len(cases) != len(set(cases)):
        raise ValueError("Expected a nonempty plan of unique cases")
    receipt = {
        "revision": plan["revision"],
        "candidate": CANDIDATE,
        "fluence_tests": 0,
        "fluence_tests_passed": 0,
        "fluence_tests_expected": 2 * sum(k.startswith("native_16_") for k in cases),
        "expected": len(cases),
        "missing": [],
        "failed": [],
        "groups": {},
        "by_redshift": {},
    }
    with TemporaryDirectory(dir=work) as directory:
        stage = Path(directory)
        with ExitStack() as files:
            writers = {}

            def emit(name, record):
                if name not in writers:
                    path = stage / f"{name}.csv"
                    stream = files.enter_context(path.open("w", newline=""))
                    writers[name] = csv.DictWriter(stream, fieldnames=list(record))
                    writers[name].writeheader()
                writers[name].writerow(record)

            groups, epochs = _collect(
                emit, _rows(work, plan, receipt), plan.get("physical", {})
            )
            _summarize(emit, groups, epochs, receipt)
        (stage / "overview.txt").write_text("\n".join(_overview(receipt)) + "\n")
        summary = stage / "summary.json"
        summary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        for path in stage.glob("*.csv"):
            path.replace(work / path.name)
        (stage / "overview.txt").replace(work / "overview.txt")
        summary.replace(work / summary.name)
