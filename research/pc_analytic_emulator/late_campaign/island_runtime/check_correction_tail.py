"""Test full-field corrections between the late N32 coeval outputs on the opposite seed.

Use the same Gadi series PYTHONPATH and --controls/--v2-release paths as
check_core_weights. Both folds fit seven coeval snapshots, optionally adding
the seven interpolated snapshots from the training seed. Each test uses
seven intermediates constructed from native inputs; the finite teacher and
frozen v2 are evaluated anew at each intermediate redshift.
"""
import argparse
from pathlib import Path

from . import check_core_weights, check_n32, correction_eval


def run(controls, release, threads, out, *, include_intermediate_training=False):
    if threads < 1:
        raise ValueError("A positive teacher thread count is required")
    seeds = (check_n32.TRAIN, check_n32.EVALUATE)
    coeval = (*check_core_weights.OTHER_COEVAL, 6.5, 6.)
    interior = [z for z in check_n32.EPOCHS if z not in coeval]
    inputs, initials, max_ledger = {}, {}, {}
    if any((out / f"seed{s}" / "summary.json").exists() for s in seeds):
        raise FileExistsError("Choose another directory for a completed stress test")
    for seed in seeds:
        ic, cases, ledger = check_n32.paired_cases(controls, seed, release, threads)
        archived = check_core_weights.add_coeval(controls, seed, release, ic, cases)
        inputs[seed], initials[seed], max_ledger[seed] = cases, ic, max(ledger, archived)

    def rows(seed, redshifts):
        return [dict(seed=seed, redshift=z, initial_conditions_sha256=initials[seed]) for z in redshifts]

    def load(row):
        native, frozen, truth = inputs[row["seed"]][row["redshift"]]
        return (native["native_es_xHI"], native["source"], native["capacity"], truth,
                frozen["xHI"], float(frozen["predicted_unabsorbed_photons"]))

    training_redshifts = (*coeval, *interior) if include_intermediate_training else coeval
    for training, held_out in (seeds, seeds[::-1]):
        correction_eval.run(rows(training, training_redshifts), rows(held_out, interior), load, out / f"seed{held_out}",
                            box_len=check_n32.BOX, expected_eval={held_out: interior})
    correction_eval.save_json(out / "design.json", dict(
        box_cMpc=check_n32.BOX, dimension=32, training_coeval_redshifts=coeval,
        training_interpolated_native_redshifts=interior if include_intermediate_training else [],
        test_interpolated_native_redshifts=interior, initial_conditions_sha256=initials,
        max_finite_teacher_relative_ledger=max_ledger,
        input_construction="Linear interpolation of native source, capacity and ES xHI between z=6.5 and 6.",
        teacher="Independent finite transport on the interpolated inputs; both coeval endpoints replayed.",
        evaluation_role="Development stress test. Each fold uses the opposite initial conditions.",
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", required=True, type=Path)
    parser.add_argument("--v2-release", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--threads", default=2, type=int)
    parser.add_argument("--include-intermediate-training", action="store_true")
    args = parser.parse_args()
    run(args.controls, args.v2_release, args.threads, args.out,
        include_intermediate_training=args.include_intermediate_training)
