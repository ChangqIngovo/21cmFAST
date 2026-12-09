"""Evaluate a neutral-field forecast against two angular samplings of the teacher."""

import numpy as np

from research.pc_transfer_emulator.budget_match.spectra import _same_shells, spectra

from .angular_mask_geometry import _periodic_labels, compare_direction
from .angular_xhi_metrics import CORE_THRESHOLD
from .campaign import primary_power


def _mask_scores(pred: np.ndarray, truth: np.ndarray, delta: np.ndarray) -> dict:
    tp = int(np.count_nonzero(pred & truth))
    fp, fn = int(pred.sum()) - tp, int(truth.sum()) - tp
    return {
        "cells": pred.size,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
        "pass_95pct": tp >= 0.95 * max(tp + fp, tp + fn) if pred.size else None,
        "mae": float(np.mean(abs(delta))) if pred.size else None,
    }


def _links(
    first: np.ndarray, second: np.ndarray, a: np.ndarray, b: np.ndarray
) -> tuple:
    """Find distinct component overlaps and strict majority-IoU matches."""
    both = (first > 0) & (second > 0)
    pair = first[both].astype(np.int64) * len(b) + second[both]
    codes, overlap = np.unique(pair, return_counts=True)
    i, j = np.divmod(codes, len(b))
    # IoU strictly above 1/2 implies a unique partner in each disjoint mask.
    matches = 2 * overlap > a[i] + b[j] - overlap
    found_a = np.zeros(len(a), dtype=bool)
    found_b = np.zeros(len(b), dtype=bool)
    found_a[i[matches]] = True
    found_b[j[matches]] = True
    return (
        np.bincount(i, minlength=len(a)),
        np.bincount(j, minlength=len(b)),
        found_a,
        found_b,
    )


def _islands(pred: np.ndarray, fine: np.ndarray, coarse: np.ndarray) -> dict:
    p, f, c = (_periodic_labels(mask) for mask in (pred, fine, coarse))
    ps, fs, cs = (np.bincount(labels[labels > 0], minlength=1) for labels in (p, f, c))
    nf, npred, match_f, match_p = _links(f, p, fs, ps)
    _, _, stable, _ = _links(f, c, fs, cs)

    def counts(selected_f: np.ndarray, selected_p: np.ndarray) -> dict:
        n_fine, n_pred = int(selected_f.sum()), int(selected_p.sum())
        matched_f = int(np.count_nonzero(selected_f & match_f))
        matched_p = int(np.count_nonzero(selected_p & match_p))
        n_stable = int(np.count_nonzero(selected_f & stable))
        recovered = int(np.count_nonzero(selected_f & stable & match_f))
        return {
            "teacher_islands": n_fine,
            "predicted_islands": n_pred,
            "missed_islands": int(np.count_nonzero(selected_f & (nf == 0))),
            "false_islands": int(np.count_nonzero(selected_p & (npred == 0))),
            "split_teacher_islands": int(np.count_nonzero(selected_f & (nf > 1))),
            "merged_predicted_islands": int(np.count_nonzero(selected_p & (npred > 1))),
            "matched_teacher_iou_gt_half": matched_f,
            "matched_predicted_iou_gt_half": matched_p,
            "island_precision_iou_gt_half": matched_p / n_pred if n_pred else None,
            "island_recall_iou_gt_half": matched_f / n_fine if n_fine else None,
            "stable_teacher_islands": n_stable,
            "stable_teacher_islands_recovered": recovered,
            "stable_island_recall": recovered / n_stable if n_stable else None,
        }

    summary = counts(fs > 0, ps > 0)
    summary["matched_iou_gt_half"] = int(match_f.sum())
    summary["by_size"] = []
    for lo, hi in ((1, 1), (2, 7), (8, 31), (32, 127), (128, None)):
        top = hi if hi is not None else fine.size
        summary["by_size"].append(
            {
                "min_cells": lo,
                "max_cells": hi,
                **counts((fs >= lo) & (fs <= top), (ps >= lo) & (ps <= top)),
            }
        )
    # Aggregate by component volume without scanning the grid once per volume.
    distributions = {
        "teacher_islands": fs,
        "predicted_islands": ps,
        "stable_teacher_islands": fs[stable],
        "stable_teacher_islands_recovered": fs[stable & match_f],
        "false_islands": ps[npred == 0],
        "split_teacher_islands": fs[nf > 1],
        "merged_predicted_islands": ps[npred > 1],
    }
    sizes = np.union1d(fs[fs > 0], ps[ps > 0])
    rows = {int(n): {"cells": int(n)} for n in sizes}
    for name, component_sizes in distributions.items():
        values, frequencies = np.unique(
            component_sizes[component_sizes > 0], return_counts=True
        )
        counts_by_size = dict(zip(values.tolist(), frequencies.tolist(), strict=True))
        for n, row in rows.items():
            row[name] = counts_by_size.get(n, 0)
    summary["by_exact_size"] = list(rows.values())
    return summary


def _power(pred: np.ndarray, fine: np.ndarray, capacity: np.ndarray) -> dict:
    mine, ref = spectra(pred, capacity), spectra(fine, capacity)
    _same_shells(ref, mine)
    primary = np.asarray(ref["primary_shell"], dtype=bool)
    mean_pred, mean_ref = (
        float((pred * capacity).mean()),
        float((fine * capacity).mean()),
    )
    report = primary_power(
        mine["delta2_B"], ref["delta2_B"], primary, mean_pred, mean_ref
    )
    report["shells"] = []
    for i in np.flatnonzero(primary):
        model, truth = mine["delta2_B"][i], ref["delta2_B"][i]
        ratio = model / truth if truth > 0 else None
        report["shells"].append(
            {
                "k_cMpc_inv": ref["k_cMpc_inv"][i],
                "modes": ref["modes"][i],
                "predicted_delta2_B": model,
                "teacher_delta2_B": truth,
                "raw_ratio": ratio,
                "mean_normalized_ratio": ratio * (mean_ref / mean_pred) ** 2
                if ratio is not None and mean_pred > 0 and mean_ref > 0
                else None,
            }
        )
    return report


def score_fields(
    predicted: np.ndarray,
    teacher_fine: np.ndarray,
    teacher_coarse: np.ndarray,
    capacity: np.ndarray,
) -> dict:
    """Compare a prediction with co-registered periodic 256 cMpc neutral fields.

    Parameters
    ----------
    predicted, teacher_fine, teacher_coarse : ndarray
        Coeval volume neutral fractions on the same cubic grid.
    capacity : ndarray
        Positive hydrogen capacity (1 + density contrast) on the native grid.

    Returns
    -------
    dict
        All-cell continuous errors, threshold metrics on the entire fine field and
        on teacher agreement/disagreement subsets, and raw and normalized primary
        shell powers. All fine islands enter detection and all predicted islands
        enter false-island accounting. Zero shared cells define misses and false
        islands; overlaps with multiple partners define splits and merges. An
        IoU strictly above 0.5 defines a unique recovery and a stable teacher
        island under refinement. Size bins use the full sizes of the respective
        masks. Displacements are periodic cell-centre distances in grid spacings.
    """
    pred, fine, coarse, cap = (
        np.asarray(a, dtype=np.float64)
        for a in (predicted, teacher_fine, teacher_coarse, capacity)
    )
    if pred.ndim != 3 or len(set(pred.shape)) != 1 or pred.size == 0:
        raise ValueError("Neutral fields require a nonempty cubic grid")
    if any(
        a.shape != pred.shape or not np.isfinite(a).all()
        for a in (pred, fine, coarse, cap)
    ):
        raise ValueError("All fields and capacity must be finite on a shared grid")
    if cap.min() <= 0 or any(a.min() < 0 or a.max() > 1 for a in (pred, fine, coarse)):
        raise ValueError("Expected positive capacity and neutral fractions in [0, 1]")

    p, f, c = (a > CORE_THRESHOLD for a in (pred, fine, coarse))
    stable = f == c
    delta = pred - fine
    mask = _mask_scores(p, f, delta)
    return {
        "mae": mask["mae"],
        "rmse": float(np.sqrt(np.mean(delta**2))),
        "mean_signed_error": float(delta.mean()),
        "predicted_xhi_volume": float(pred.mean()),
        "teacher_xhi_volume": float(fine.mean()),
        "mask": mask,
        "stable_mask": _mask_scores(p[stable], f[stable], delta[stable]),
        "uncertain_mask": _mask_scores(p[~stable], f[~stable], delta[~stable]),
        "islands": _islands(p, f, c),
        "power": _power(pred, fine, cap),
        "displacements": {
            "predicted_only": compare_direction(p, f),
            "teacher_only": compare_direction(f, p),
        },
    }
