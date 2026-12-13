"""Separate singleton errors from larger island failures in paired 8L folds.

Use the module with a completed summary path and a separate output directory
to inspect an earlier run. Only the component counts are needed.
"""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def _counts(field: dict) -> dict:
    """Partition singletons exactly using the strict IoU > 1/2 rule."""
    bins = field["by_size"]
    if [(b["min_cells"], b["max_cells"]) for b in bins] != [
        (1, 1),
        (2, 7),
        (8, 31),
        (32, 127),
        (128, None),
    ]:
        raise ValueError("Expected the five island size bins")
    single = bins[0]
    matched = single["matched_teacher_iou_gt_half"]
    missed = single["missed_islands"]
    false = single["false_islands"]
    # A singleton overlaps a k-cell component at IoU = 1/k. Only k=1
    # passes, so every nonzero overlap left over involves a larger partner.
    stable = sum(b["stable_teacher_islands"] for b in bins)
    recovered = sum(b["stable_teacher_islands_recovered"] for b in bins)
    result = {
        "matched_1": matched,
        "missed_1": missed,
        "attached_1": single["teacher_islands"] - matched - missed,
        "false_1": false,
        "detached_1": single["predicted_islands"] - matched - false,
        "stable_recovered": recovered,
        "stable_total": stable,
        "gap_95": max(0, (95 * stable + 99) // 100 - recovered),
        "missed": sum(b["missed_islands"] for b in bins),
        "false": sum(b["false_islands"] for b in bins),
        "unmatched_8plus": sum(
            b["teacher_islands"] - b["matched_teacher_iou_gt_half"] for b in bins[2:]
        ),
        "stable_lost_8plus": sum(
            b["stable_teacher_islands"] - b["stable_teacher_islands_recovered"]
            for b in bins[2:]
        ),
        "missed_8plus": sum(b["missed_islands"] for b in bins[2:]),
        "false_8plus": sum(b["false_islands"] for b in bins[2:]),
    }
    if (
        matched != single["matched_predicted_iou_gt_half"]
        or result["missed"] != field["missed_islands"]
        or result["false"] != field["false_islands"]
        or recovered > stable
        or min(result.values()) < 0
    ):
        raise ValueError("Inconsistent island counts")
    return result


def _line(mode: str, seed: str, arm: str, row: dict) -> str:
    stable = f"{row['stable_recovered']}/{row['stable_total']}"
    return (
        f"{mode:<14} {seed:>6} {arm:>7}  "
        f"{row['matched_1']:>4} {row['missed_1']:>5} {row['attached_1']:>7} "
        f"{row['false_1']:>6} {row['detached_1']:>7} {stable:>11} "
        f"{row['gap_95']:>5} {row['missed']:>4} {row['false']:>5} "
        f"{row['unmatched_8plus']:>5} {row['stable_lost_8plus']:>5} "
        f"{row['missed_8plus']:>5} {row['false_8plus']:>6}\n"
    )


def write_report(work: Path, folds: dict) -> dict:
    """Write topology.txt atomically and return the per-field diagnostics.

    Parameters
    ----------
    work : Path
        Output directory for this study.
    folds : dict
        Paired scores keyed by seed, then mode, with per-arm size bins.

    Returns
    -------
    dict
        Per-mode fields and totals. The total gap sums the extra stable
        matches needed to reach 95 percent separately in each field.
        The independent requirement of zero false islands applies at all sizes.
    """
    modes = next(iter(folds.values()), {}).keys()
    if not modes or any(f.keys() != modes for f in folds.values()):
        raise ValueError("Expected nonempty paired folds with identical models")
    lines = [
        "model            seed   slope   hit1 miss1 attach1 false1 detach1      stable gap95 miss false  bad8 lost8 miss8 false8\n"
    ]
    report = {}
    for mode in modes:
        rows, totals = {}, {}
        for seed, fold in folds.items():
            fields = fold[mode]["fields"]
            if set(fields) != {"falling", "rising"}:
                raise ValueError("Expected both slopes for every model and seed")
            rows[str(seed)] = {}
            for arm in ("falling", "rising"):
                row = _counts(fields[arm])
                rows[str(seed)][arm] = row
                lines.append(_line(mode, str(seed), arm, row))
                for name, count in row.items():
                    totals[name] = totals.get(name, 0) + count
        report[mode] = {"fields": rows, "totals": totals}
        lines.append(_line(mode, "all", "both", totals))
    lines.append(
        "\n1 = singleton. hit1 matches exactly. attach1 is in a larger prediction. "
        "detach1 is in a larger reference.\n"
        "miss and false require zero overlap, across all sizes unless suffixed.\n"
        "stable counts recovered / stable reference islands. gap95 sums per-field "
        "shortfalls. Each field also requires zero false islands.\n"
        "8 = at least 8 grids. bad8 counts unmatched reference islands (IoU <= 0.5). "
        "lost8 counts their stable subset.\n"
    )
    work.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=work, delete=False) as output:
        output.writelines(lines)
    Path(output.name).replace(work / "topology.txt")
    return report


def _main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.output.resolve() == args.summary.resolve().parent:
        raise ValueError("Choose a separate output directory")
    doc = json.loads(args.summary.read_text())
    if doc.get("complete") is not True:
        raise ValueError("Expected a complete campaign")
    write_report(args.output, doc["folds"])


if __name__ == "__main__":
    _main()
