"""Distances and connected components of strong-neutral masks on a periodic grid."""

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _periodic_labels(mask: np.ndarray) -> np.ndarray:
    """Label face-connected islands, including links across opposite box faces."""
    labels, count = ndimage.label(
        mask, structure=ndimage.generate_binary_structure(3, 1)
    )
    seams = []
    for axis in range(3):
        low = labels.take(0, axis=axis)
        high = labels.take(-1, axis=axis)
        join = (low != 0) & (high != 0) & (low != high)
        if join.any():
            seams.append(np.column_stack((low[join], high[join])))
    if not seams:
        return labels

    first, second = np.concatenate(seams).T
    graph = coo_matrix(
        (np.ones(first.size, dtype=bool), (first - 1, second - 1)),
        shape=(count, count),
    )
    _, groups = connected_components(graph, directed=False)
    remap = np.empty(count + 1, dtype=labels.dtype)
    remap[0] = 0
    remap[1:] = groups + 1
    return remap[labels]


def compare_direction(source: np.ndarray, target: np.ndarray) -> dict:
    """Measure the distance from source-only cells and islands to the target.

    Parameters
    ----------
    source, target : ndarray of bool
        Neutral masks on the same three-dimensional periodic grid with equal
        cell spacing in all directions.

    Returns
    -------
    dict
        Cell counts, nearest-target Euclidean distances in grid spacings and
        counts and sizes of six-connected source islands. A distant island has
        no target cell within one grid spacing of any of its cells. An empty
        target counts all source cells as beyond one spacing and has undefined
        distance statistics. An empty difference has undefined fractions and
        distance statistics.
    """
    source, target = np.asarray(source), np.asarray(target)
    if source.shape != target.shape or source.ndim != 3 or 0 in source.shape:
        raise ValueError("Masks must have the same nonempty three-dimensional shape")
    if source.dtype != np.bool_ or target.dtype != np.bool_:
        raise ValueError("Masks must have boolean dtype")

    labels = _periodic_labels(source)
    sizes = np.bincount(labels[source], minlength=1)
    overlapping = np.zeros(sizes.shape, dtype=bool)
    overlapping[labels[source & target]] = True
    no_overlap = (sizes > 0) & ~overlapping
    distant = no_overlap.copy()

    changed = source & ~target
    changed_cells = int(np.count_nonzero(changed))
    target_cells = int(np.count_nonzero(target))
    within_one = 0
    median = p95 = maximum = None
    if changed_cells and target_cells:
        tree = cKDTree(np.argwhere(target), boxsize=source.shape)
        distances, _ = tree.query(np.argwhere(changed))
        near = distances <= 1.0
        within_one = int(np.count_nonzero(near))
        distant[labels[changed][near]] = False
        median, p95 = map(float, np.percentile(distances, [50, 95]))
        maximum = float(distances.max())

    return {
        "source_cells": int(sizes.sum()),
        "target_cells": target_cells,
        "changed_cells": changed_cells,
        "within_one_cell": within_one,
        "beyond_one_cell": changed_cells - within_one,
        "within_one_fraction": within_one / changed_cells if changed_cells else None,
        "distance_median_cells": median,
        "distance_p95_cells": p95,
        "distance_max_cells": maximum,
        "source_islands": int(np.count_nonzero(sizes)),
        "no_overlap_islands": int(np.count_nonzero(no_overlap)),
        "no_overlap_island_cells": int(sizes[no_overlap].sum()),
        "largest_no_overlap_island_cells": int(sizes[no_overlap].max(initial=0)),
        "distant_islands": int(np.count_nonzero(distant)),
        "distant_island_cells": int(sizes[distant].sum()),
        "largest_distant_island_cells": int(sizes[distant].max(initial=0)),
    }
