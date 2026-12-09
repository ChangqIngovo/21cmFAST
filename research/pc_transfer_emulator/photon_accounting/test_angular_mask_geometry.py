"""Test spatial diagnostics for 6-connected islands in periodic neutral masks."""

import numpy as np

from .angular_mask_geometry import compare_direction


def _mask(*coords: tuple[int, int, int]) -> np.ndarray:
    mask = np.zeros((8, 8, 8), dtype=bool)
    for pos in coords:
        mask[pos] = True
    return mask


def test_wrapped_islands_and_partial_overlap() -> None:
    """Join islands across all three faces and test complete components for overlap."""
    source = _mask(
        (0, 0, 0),
        (7, 0, 0),
        (7, 7, 0),
        (7, 7, 7),
        (0, 4, 0),
        (1, 4, 0),
        (3, 2, 4),
        (3, 2, 5),
    )
    target = _mask((0, 0, 0), (7, 4, 0))
    stats = compare_direction(source, target)
    assert stats["source_cells"] == 8
    assert stats["target_cells"] == 2
    assert stats["source_islands"] == 3
    assert stats["changed_cells"] == 7
    assert stats["within_one_cell"] == 2
    assert stats["beyond_one_cell"] == 5
    assert stats["no_overlap_islands"] == 2
    assert stats["no_overlap_island_cells"] == 4
    assert stats["largest_no_overlap_island_cells"] == 2
    assert stats["distant_islands"] == 1
    assert stats["distant_island_cells"] == stats["largest_distant_island_cells"] == 2

    reverse = compare_direction(target, source)
    assert reverse["changed_cells"] == reverse["no_overlap_islands"] == 1
    assert reverse["within_one_cell"] == 1
    assert reverse["distant_islands"] == 0


def test_periodic_euclidean_distances_and_diagonal_islands() -> None:
    """Separate a touching corner from a face neighbour using periodic distances."""
    stats = compare_direction(_mask((7, 0, 0), (7, 7, 7)), _mask((0, 0, 0)))
    assert stats["source_islands"] == stats["no_overlap_islands"] == 2
    assert stats["within_one_cell"] == stats["beyond_one_cell"] == 1
    assert stats["distant_islands"] == 1
    assert stats["within_one_fraction"] == 0.5
    np.testing.assert_allclose(
        [
            stats["distance_median_cells"],
            stats["distance_p95_cells"],
            stats["distance_max_cells"],
        ],
        np.quantile([1, np.sqrt(3)], [0.5, 0.95, 1.0]),
        rtol=0,
        atol=1e-12,
    )


def test_empty_and_identical_masks() -> None:
    """Distinguish zero changed cells from changed cells with an empty target."""
    empty = _mask()
    islands = _mask((0, 0, 0), (7, 0, 0), (4, 4, 4))
    for source, target in ((islands, islands), (empty, empty), (empty, islands)):
        stats = compare_direction(source, target)
        assert stats["changed_cells"] == stats["within_one_cell"] == 0
        assert stats["within_one_fraction"] is None
        assert stats["distance_median_cells"] is None
        assert stats["distance_max_cells"] is None
        assert stats["no_overlap_islands"] == stats["distant_islands"] == 0

    stats = compare_direction(islands, empty)
    assert stats["beyond_one_cell"] == stats["changed_cells"] == 3
    assert stats["within_one_fraction"] == 0
    assert stats["distance_p95_cells"] is None
    assert stats["no_overlap_islands"] == stats["distant_islands"] == 2
    assert stats["distant_island_cells"] == 3
    assert stats["largest_distant_island_cells"] == 2
