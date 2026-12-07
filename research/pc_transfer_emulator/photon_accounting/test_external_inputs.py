"""Check strict native input provenance and cross-build tolerances."""

import pytest

from .external_inputs import _verify


def test_cross_build_policy_and_explicit_hashes() -> None:
    """A regeneration mismatch reports both sets of input digests."""
    hashes = {"source": ("new_src", "ref_src"), "capacity": ("new_cap", "ref_cap")}
    with pytest.raises(ValueError, match="Input hashes differ") as why:
        _verify(hashes, {"stock": 0}, False)
    assert all(value in str(why.value) for pair in hashes.values() for value in pair)
    assert (
        _verify(hashes, {"stock": 1e-8}, True)
        == "same_seed_cross_build_scalar_agreement"
    )
    exact = {"source": ("a", "a"), "capacity": ("b", "b")}
    assert _verify(exact, {"stock": 0}, False) == "exact_local_sweep"


@pytest.mark.parametrize("error", [1e-4, float("nan"), float("inf")])
def test_counts_or_stock_fail_for_either_build_policy(error: float) -> None:
    """A changed scalar fails independent of the hash policy."""
    for flag in (True, False):
        with pytest.raises(ValueError, match="Native controls differ"):
            _verify({"source": ("a", "a")}, {"stock": error}, flag)
