"""Read paired neutral fractions on a distant neutral island and its surface."""

import numpy as np

from .angular_mask_geometry import _periodic_labels
from .angular_xhi_metrics import region_stats


def _within_one(mask: np.ndarray) -> np.ndarray:
    """Include the mask and all face neighbours across periodic boundaries."""
    expanded = mask.copy()
    for axis in range(3):
        expanded |= np.roll(mask, 1, axis) | np.roll(mask, -1, axis)
    return expanded


def _cell_values(x96: np.ndarray, x384: np.ndarray, mask: np.ndarray) -> dict:
    base, refined = x96[mask], x384[mask]
    return {
        "stats": region_stats(base, refined),
        "cells": [
            {
                "ijk": ijk.tolist(),
                "xHI_96": float(a),
                "xHI_384": float(b),
                "delta_384_minus_96": float(b) - float(a),
            }
            for ijk, a, b in zip(np.argwhere(mask), base, refined, strict=True)
        ],
    }


def focus_island(x96: np.ndarray, x384: np.ndarray) -> dict:
    """Locate the largest distant 96-direction island and compare its cell values.

    Parameters
    ----------
    x96, x384 : ndarray
        Continuous neutral fractions at 96 and 384 directions on the same lattice.

    Returns
    -------
    dict
        Paired values on the selected island and its external six-neighbour shell.
        An eligible island is face-connected at xHI > 0.9 with all its cells
        farther than one grid spacing from the 384-direction mask. For a tie,
        choose the island containing the lexicographically smallest grid index.
        A missing candidate has null island and shell records.
    """
    if x96.shape != x384.shape or x96.ndim != 3 or 0 in x96.shape:
        raise ValueError("Expected two fields on the same nonempty 3D lattice")
    strong96, strong384 = x96 > 0.9, x384 > 0.9
    labels = _periodic_labels(strong96)
    sizes = np.bincount(labels[strong96], minlength=1)
    sizes[labels[_within_one(strong384)]] = 0
    largest = int(sizes.max())
    result = {
        "member_count": largest,
        "distant_island_count": int(np.count_nonzero(sizes)),
        "largest_tie_count": int(np.count_nonzero(sizes == largest)) if largest else 0,
        "anchor_ijk": None,
        "island": None,
        "shell": None,
    }
    if largest:
        first = int(np.argmax(sizes[labels] == largest))
        island = labels == labels.flat[first]
        result.update(
            anchor_ijk=[int(i) for i in np.unravel_index(first, labels.shape)],
            island=_cell_values(x96, x384, island),
            shell=_cell_values(x96, x384, _within_one(island) & ~island),
        )
    return result
