"""Run a structured synthetic pilot of neutral-island prediction on independent seeds."""

import argparse
import fcntl
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from research.pc_transfer_emulator.budget_match.spectra import spectra
from research.pc_transfer_emulator.validated.run import write

from . import final_teacher_check as teacher
from . import island_emulator as emulator
from .angular_xhi_metrics import CORE_THRESHOLD
from .campaign import primary_power
from .island_score import _islands, _mask_scores
from .pretraining_audit import SPLITS

TRAIN = SPLITS["train"][:2]
VALIDATION = SPLITS["validation"][0]
BLIND = SPLITS["blind"][0]
CANDIDATES = ("frozen", "uniform", "island_weighted")
BOX = 32.0
REDSHIFT = 6.5


def _draw(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    white = rng.normal(size=(16,) * 3)

    def density(scale: float) -> np.ndarray:
        value = gaussian_filter(white, scale, mode="wrap")
        return (value - value.mean()) / value.std()

    large, small = density(2.1), density(0.65)
    capacity = np.exp(0.23 * large + 0.18 * small)
    capacity /= capacity.mean()
    weights = np.exp(1.3 * large + 0.5 * small)
    count = rng.poisson(0.18 * weights / weights.mean())
    source = (
        count * (1.0 + np.maximum(small, 0.0)) * 0.5 + 0.01 * weights / weights.mean()
    )
    source *= 0.87 * capacity.sum() / source.sum()
    return source, capacity


def _sample(work: Path, seed: int, coarse: int, fine: int, threads: int) -> tuple:
    source, capacity = _draw(seed)
    stamp = {
        "seed": seed,
        "source_sha": teacher._digest(source),
        "capacity_sha": teacher._digest(capacity),
        "box_len": BOX,
        "redshift": REDSHIFT,
        "periods": 8,
        "doses": 32,
    }
    fields, ledgers = {}, {}
    for count in (coarse, fine):
        case = work / f"seed{seed}" / f"d{count}"
        case.mkdir(parents=True, exist_ok=True)
        fields[count], audit = teacher._solve_doses(
            source,
            capacity,
            REDSHIFT,
            BOX,
            (8, count, 32),
            threads,
            case,
            dict(stamp, q=count),
            folded=True,
        )
        ledgers[count] = audit
    initial, reserve = emulator.frozen(source, capacity, box_len=BOX, threads=threads)
    return (
        seed,
        source,
        capacity,
        initial,
        reserve,
        fields[fine],
        fields[coarse],
    ), ledgers


def _score(
    pred: np.ndarray, fine: np.ndarray, coarse: np.ndarray, capacity: np.ndarray
) -> dict:
    mask, truth = pred > CORE_THRESHOLD, fine > CORE_THRESHOLD
    scores = _mask_scores(mask, truth, pred - fine)
    denom = 2 * scores["tp"] + scores["fn"] + scores["fp"]
    objects = _islands(mask, truth, coarse > CORE_THRESHOLD)
    model_power, reference = spectra(pred, capacity, BOX), spectra(fine, capacity, BOX)
    power = primary_power(
        model_power["delta2_B"],
        reference["delta2_B"],
        np.asarray(reference["primary_shell"], dtype=bool),
        float((capacity * pred).mean()),
        float((capacity * fine).mean()),
    )
    return {
        **scores,
        "core_f1": 2 * scores["tp"] / denom if denom else None,
        "stable_islands": objects["stable_teacher_islands"],
        "recovered_stable": objects["stable_teacher_islands_recovered"],
        "predicted_islands": objects["predicted_islands"],
        "false_islands": objects["false_islands"],
        "unmatched_predictions_iou50": (
            objects["predicted_islands"] - objects["matched_iou_gt_half"]
        ),
        "primary_shells": power["primary_shells"],
        "raw_power_max_fractional_error": power["max_primary_fractional_power_error"],
        "normalized_power_max_fractional_error": power[
            "max_primary_normalized_fractional_power_error"
        ],
    }


def _evaluate(sample: tuple, model: dict, names: tuple) -> dict:
    _, source, capacity, initial, reserve, fine, coarse = sample
    scores = {}
    for name in names:
        field, audit = emulator.predict(
            model, name, source, capacity, initial, reserve, box_len=BOX
        )
        scores[name] = {
            **_score(field, fine, coarse, capacity),
            "ledger": audit["relative_photon_residual"],
        }
    return scores


def _select(scores: dict) -> str:
    def rank(name: str) -> tuple:
        f1 = scores[name]["core_f1"]
        return (f1 if f1 is not None else -1.0, -scores[name]["mae"])

    return max(CANDIDATES, key=rank)


def run_pilot(work: Path, threads: int) -> dict:
    """Fit on two synthetic native draws, select on a third and score a fourth.

    Parameters
    ----------
    work : Path
        Directory for resumable transport checkpoints and scored results.
    threads : int
        OpenMP threads per transport solve, between 1 and 32.

    Returns
    -------
    dict
        Pilot geometry and origin, per-seed teacher ledgers, validation ranking
        and scores on an independent 1536-direction reference.
    """
    if not 1 <= threads <= 32:
        raise ValueError("Choose between 1 and 32 OpenMP threads")
    work.mkdir(parents=True, exist_ok=True)
    audits = {}
    with (work / "pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        training = []
        for seed in TRAIN:
            sample, audits[seed] = _sample(work, seed, 96, 384, threads)
            training.append(sample)
        model = emulator.fit(training, box_len=BOX)
        validation_sample, audits[VALIDATION] = _sample(
            work, VALIDATION, 96, 384, threads
        )
        validation = _evaluate(validation_sample, model, CANDIDATES)
        selected = _select(validation)
        write(
            work / "pilot_selection.json",
            {
                "selected": selected,
                "candidates": list(CANDIDATES),
                "rule": "Largest validation core F1, then lowest full-field MAE; registration order breaks ties",
                "validation": validation,
                "model_sha256": teacher._checksum(model),
            },
        )
        blind_sample, audits[BLIND] = _sample(work, BLIND, 384, 1536, threads)
        blind = _evaluate(
            blind_sample, model, tuple(dict.fromkeys(("frozen", selected)))
        )
        _, _, capacity, _, _, fine, coarse = blind_sample
        summary = {
            "origin": "Synthetic periodic lognormal capacity, clustered Poisson sources and diffuse emission",
            "geometry": {
                "dimension": 16,
                "box_len_cMpc": BOX,
                "redshift": REDSHIFT,
                "tracing_periods": 8,
                "doses": 32,
                "emitted_per_H": 0.87,
            },
            "splits": {"train": list(TRAIN), "validation": VALIDATION, "blind": BLIND},
            "angular_pairs": {"train_validation": [96, 384], "blind": [384, 1536]},
            "model_sha256": teacher._checksum(model),
            "selected": selected,
            "threshold": CORE_THRESHOLD,
            "validation": validation,
            "blind": blind,
            "teacher_audits": audits,
            "blind_teacher_change": _score(coarse, fine, coarse, capacity),
        }
        write(work / "pilot_summary.json", summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--threads", type=int, default=2)
    args = cli.parse_args()
    result = run_pilot(args.work, args.threads)
    sys.stdout.write(
        json.dumps({"selected": result["selected"], "blind": result["blind"]}, indent=2)
        + "\n"
    )
