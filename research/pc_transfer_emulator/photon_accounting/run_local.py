"""Regenerate the 256 cMpc slope comparison from native initial conditions."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from .local_results import ARMS, EPOCHS, SEEDS, run
from .local_score import score_file

ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = ROOT / "research" / "pc_transfer_emulator" / "native_replay" / "native_template.json"
ARCHIVE = ROOT / "research" / "pc_transfer_emulator" / "budget_match" / "results_l256" / "budget_audit.csv"


def regenerate(cohort, grid, epochs, args):
    native = cohort / "native"
    summary = native / "result.json"
    if summary.exists():
        cached = json.loads(summary.read_text())
        expected = {(s, z, a) for s in SEEDS for z in epochs for a in ARMS}
        keys = [(r["seed"], r["z"], r["arm"]) for r in cached["rows"]]
        if (cached["HII_DIM"] != grid or cached["DIM"] != grid * 3 or cached["box_cMpc"] != 256
                or cached["native_library_sha256"] != hashlib.sha256(args.shared_library.read_bytes()).hexdigest()
                or cached["template_sha256"] != hashlib.sha256(TEMPLATE.read_bytes()).hexdigest()
                or len(keys) != len(expected) or set(keys) != expected):
            raise ValueError(f"Existing native output does not match this experiment: {summary}")
    else:
        native.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(ROOT / "tools" / "validate_lagrangian_slope.py"),
                   "--grid", str(grid), "--shared-library", str(args.shared_library),
                   "--seeds", *map(str, SEEDS), "--redshifts", *map(str, epochs),
                   "--template", str(TEMPLATE), "--save-fields", "--output", str(native)]
        subprocess.run(command, check=True)

    scores = cohort / "scores"
    for seed in SEEDS:
        for z in epochs:
            for arm in ARMS:
                for slope, alpha in (("falling", -.5), ("rising", .5)):
                    fields = native / f"N{grid}" / f"seed{seed}" / f"z{z:g}" / f"{arm}_{slope}" / "fields.npz"
                    score_file(fields, scores, seed, z, arm, alpha, args.threads,
                               args.periodic_threads, cohort / "teachers" if args.save_teacher else None)
    return scores


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--shared-library", type=Path, required=True, help="Compiled native 21cmFAST ABI")
    cli.add_argument("--work", type=Path, required=True, help="Native fields and resumable per-coeval metrics")
    cli.add_argument("--output", type=Path, required=True, help="Destination for complete aggregate tables")
    cli.add_argument("--archive-budget-audit", type=Path, default=ARCHIVE)
    cli.add_argument("--include-fine", action="store_true", help="Also run all 12 N128 cases at z=7.5")
    cli.add_argument("--threads", type=int, default=2, help="Threads in each finite transport solve")
    cli.add_argument("--periodic-threads", type=int, default=1, help="Filter workers in the periodic candidate")
    cli.add_argument("--save-teacher", action="store_true", help="Keep each independently computed finite grid")
    args = cli.parse_args()
    coarse = regenerate(args.work / "N32", 32, EPOCHS, args)
    fine = regenerate(args.work / "N128", 128, (7.5,), args) if args.include_fine else None
    summary = run(coarse, fine, args.output, args.archive_budget_audit, SEEDS)
    print({k: v["coevals_per_method"] for k, v in summary["resolutions"].items()})


if __name__ == "__main__":
    main()
