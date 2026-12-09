"""Summarize neutral islands by size and signed neutral-density power errors by physical k."""

import argparse
import itertools
import json
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from statistics import median

import numpy as np

from research.pc_transfer_emulator.validated.run import write

from . import island_v3_gadi_data as archive
from .island_v3_study import POWER_TOL

_COUNTS = (
    "teacher_islands",
    "stable_teacher_islands",
    "stable_teacher_islands_recovered",
    "predicted_islands",
    "false_islands",
    "split_teacher_islands",
    "merged_predicted_islands",
)


def _objects(rows: list[dict], key: str) -> list[dict]:
    counts = defaultdict(lambda: dict.fromkeys(_COUNTS, 0))
    for row in rows:
        for item in row["islands"].get(key, []):
            bounds = (
                (item["cells"],)
                if key == "by_exact_size"
                else (item["min_cells"], item["max_cells"])
            )
            for name in _COUNTS:
                counts[bounds][name] += item[name]
    result = []
    for bounds in sorted(counts):
        totals = counts[bounds]
        label = (
            {"cells": bounds[0]}
            if len(bounds) == 1
            else dict(zip(("min_cells", "max_cells"), bounds, strict=True))
        )
        stable, found = (
            totals["stable_teacher_islands"],
            totals["stable_teacher_islands_recovered"],
        )
        result.append(
            {
                **label,
                **totals,
                "stable_missed": stable - found,
                "stable_recall": found / stable if stable else None,
            }
        )
    return result


def _spectra(rows: list[tuple[str, dict]], key: str, edges: tuple[float, ...]) -> dict:
    pooled = [[] for _ in range(len(edges) + 1)]
    total = completed = passed = 0
    worst = []
    joint_peaks = []
    for name, row in rows:
        power = row.get(key)
        if power is None:
            continue
        total += 1
        completed += int(power["reference_within_one_ulp_of_ionized"])
        passed += int(power["pass"])
        for entry in power["bins"]:
            pooled[bisect_right(edges, entry["k"])].append((name, entry))
        jointly_defined = [
            max(abs(entry["signed_raw"]), abs(entry["signed_normalized"]))
            for entry in power["bins"]
            if entry["signed_raw"] is not None
            and entry["signed_normalized"] is not None
        ]
        if jointly_defined:
            joint_peaks.append(max(jointly_defined))
        finite = [entry for entry in power["bins"] if entry["signed_raw"] is not None]
        if finite:
            peak = max(finite, key=lambda entry: abs(entry["signed_raw"]))
            worst.append(
                {
                    "case": name,
                    "k_cMpc_inv": peak["k"],
                    "signed_raw": peak["signed_raw"],
                    "signed_normalized": peak["signed_normalized"],
                    "cross_correlation": peak["cross_correlation"],
                }
            )
    bands = []
    for i, group in enumerate(pooled):
        entries = [b for _, b in group]
        raw = [b["signed_raw"] for b in entries if b["signed_raw"] is not None]
        norm = [
            b["signed_normalized"]
            for b in entries
            if b["signed_normalized"] is not None
        ]
        cross = [
            b["cross_correlation"]
            for b in entries
            if b["cross_correlation"] is not None
        ]
        paired = [
            b
            for b in entries
            if b["signed_raw"] is not None and b["signed_normalized"] is not None
        ]
        bands.append(
            {
                "k_min_inclusive_cMpc_inv": 0.0 if not i else edges[i - 1],
                "k_max_exclusive_cMpc_inv": edges[i] if i < len(edges) else None,
                "contributing_fields": len({name for name, _ in group}),
                "field_shells": len(entries),
                "finite_raw_shells": len(raw),
                "undefined_raw_shells": len(entries) - len(raw),
                "finite_normalized_shells": len(norm),
                "undefined_normalized_shells": len(entries) - len(norm),
                "defined_both_shells": len(paired),
                "defined_both_passing": sum(int(b["pass"]) for b in paired),
                "median_signed_raw_error": median(raw) if raw else None,
                "median_absolute_raw_error": median(map(abs, raw)) if raw else None,
                "max_absolute_raw_error": max(map(abs, raw), default=None),
                "median_absolute_normalized_error": median(map(abs, norm))
                if norm
                else None,
                "max_absolute_normalized_error": max(map(abs, norm), default=None),
                "median_cross_correlation": median(cross) if cross else None,
            }
        )
    peaks = [abs(f["signed_raw"]) for f in worst]
    return {
        "fields_with_spectra": total,
        "fields_with_defined_raw_shell": len(peaks),
        "fields_without_defined_raw_shell": total - len(peaks),
        "median_per_field_worst_raw_error": median(peaks) if peaks else None,
        "mean_per_field_worst_raw_error": sum(peaks) / len(peaks) if peaks else None,
        "mean_per_field_worst_raw_excess_over_tolerance": (
            sum(max(p - POWER_TOL, 0.0) for p in peaks) / len(peaks) if peaks else None
        ),
        "fields_with_jointly_defined_shell": len(joint_peaks),
        "median_per_field_worst_raw_or_normalized_error": median(joint_peaks)
        if joint_peaks
        else None,
        "roundoff_reference_fields": completed,
        "fields_passing_power": passed,
        "bands": bands,
        "worst_defined_raw_shell_by_field": worst,
    }


def summarize(
    scores: Iterable[tuple[str, dict]], edges: Sequence[float] = (0.5, 1.0)
) -> dict:
    """Pool field-shells using one vote per available field-shell and retain exact island sizes when saved."""
    limits = tuple(float(n) for n in edges)
    if any(not np.isfinite(n) or n <= 0 for n in limits) or any(
        a >= b for a, b in itertools.pairwise(limits)
    ):
        raise ValueError(
            "Physical k-band edges must be positive and strictly increasing"
        )
    rows = list(scores)
    if not rows or len({n for n, _ in rows}) != len(rows):
        raise ValueError("Expected nonempty, uniquely identified coeval scores")
    fields = [r for _, r in rows]
    return {
        "fields": len(rows),
        "exact_size_fields": sum("by_exact_size" in r["islands"] for r in fields),
        "objects_by_size": _objects(fields, "by_size"),
        "exact_object_sizes": _objects(fields, "by_exact_size"),
        "model": _spectra(rows, "power", limits),
        "native_384_vs_1536": _spectra(rows, "coarse_teacher_power", limits),
    }


def read_directory(campaign: Path, method: str) -> Iterator[tuple[str, dict]]:
    """Verify coeval checksums and model identity in a Gadi campaign's scores directory."""
    previous, seen = None, set()
    for path in sorted((campaign / "scores").glob("*.json")):
        row = archive.read_result(path)
        identity = json.dumps(row["identity"], sort_keys=True)
        case = json.dumps(row["case"], separators=(",", ":"))
        if case in seen or (previous is not None and previous != identity):
            raise ValueError(f"Repeated case or inconsistent model identity at {path}")
        if method not in row["methods"]:
            raise ValueError(f"Method {method!r} unavailable at {path}")
        seen.add(case)
        previous = identity
        yield case, row["methods"][method]


def main(argv: list[str] | None = None) -> None:
    """Write a size- and scale-resolved report from existing authenticated coeval records."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--campaign", required=True, type=Path)
    cli.add_argument("--method", default="distilled")
    cli.add_argument(
        "--k-edges",
        nargs="*",
        type=float,
        default=[0.5, 1.0],
        help="Internal bin boundaries in inverse cMpc",
    )
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args(argv)
    if args.output.resolve().is_relative_to((args.campaign / "scores").resolve()):
        cli.error("Output must be outside the input scores folder")
    report = summarize(read_directory(args.campaign, args.method), args.k_edges)
    write(
        args.output, {"method": args.method, "campaign": str(args.campaign), **report}
    )


if __name__ == "__main__":
    main()
