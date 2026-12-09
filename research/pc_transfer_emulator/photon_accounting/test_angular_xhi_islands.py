"""Track the largest distant island and its outer shell on the periodic grid."""

import numpy as np

from .angular_xhi_islands import focus_island


def test_wrapped_island_values_shell_and_tie_break() -> None:
    """Compare a weak crossing to a large change, excluding any near-target island."""
    base = np.zeros((8, 8, 8))
    refined = np.zeros_like(base)
    # Two distant islands have equal size. The one spanning the seam comes first.
    base[0, 2, 2], base[7, 2, 2] = 0.91, 1.0
    refined[0, 2, 2], refined[7, 2, 2] = 0.89, 0.25
    base[3, 4, 4:6] = 0.99
    # One face contact across x=0 disqualifies the entire larger island.
    base[0, 6, 0:3] = 0.99
    refined[7, 6, 0] = 0.97
    # One shared cell disqualifies this larger island as well.
    base[3, 0, 0:3] = 0.98
    refined[3, 0, 1] = 0.96
    base[5, 5, 0] = 0.9
    refined[1, 3, 2] = 0.95  # diagonal to the selected island
    info = focus_island(base, refined)
    assert info["anchor_ijk"] == [0, 2, 2]
    assert info["largest_tie_count"] == info["distant_island_count"] == 2
    assert info["member_count"] == 2
    cells = info["island"]["cells"]
    assert [c["ijk"] for c in cells] == [[0, 2, 2], [7, 2, 2]]
    np.testing.assert_allclose([c["delta_384_minus_96"] for c in cells], [-0.02, -0.75])
    assert [c["xHI_96"] for c in cells] == [0.91, 1.0]
    assert [c["xHI_384"] for c in cells] == [0.89, 0.25]
    shell = {tuple(c["ijk"]) for c in info["shell"]["cells"]}
    assert shell == {
        (1, 2, 2),
        (6, 2, 2),
        (0, 1, 2),
        (0, 3, 2),
        (0, 2, 1),
        (0, 2, 3),
        (7, 1, 2),
        (7, 3, 2),
        (7, 2, 1),
        (7, 2, 3),
    }


def test_empty_target_or_no_distant_island() -> None:
    """Handle an empty target, empty source, or a target adjacent to all islands."""
    base = np.zeros((4, 3, 2))
    refined = np.zeros_like(base)
    for i in range(2):
        if i:
            base[0, 0, 0] = 0.96
            refined[3, 0, 0] = 0.95
        info = focus_island(base, refined)
        assert info["member_count"] == info["largest_tie_count"] == 0
        assert info["distant_island_count"] == 0
        assert info["anchor_ijk"] is info["island"] is info["shell"] is None
    refined[:] = 0.9
    info = focus_island(base, refined)
    assert info["distant_island_count"] == info["member_count"] == 1
    assert len(info["shell"]["cells"]) == 5
