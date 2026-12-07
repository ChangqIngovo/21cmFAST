"""Prespecified seeds and physical acceptance criteria for the 256 cMpc ensemble."""

from pathlib import Path

CONTROL_SEEDS = (77021, 90429)
MODEL_SHA256 = "bfdabecce25ccf41646ab6406e587fcd11c687390af6d16c203992f35627d648"
MODEL_PATH = Path("research/pc_transfer_emulator/opacity_network/model.json")
METHOD = "opacity_relu_hybrid"


def seeds() -> tuple[int, ...]:
    """Return the two control seeds followed by the 62 out-of-sample IC seeds."""
    return (*CONTROL_SEEDS, 105031, 105097, 105137, 105167, *range(105201, 105259))


def redshifts() -> tuple[float, ...]:
    """Return the frozen 48 coeval redshifts in temporal order."""
    coarse = {i / 2 for i in range(6, 41)}
    late = {i / 10 for i in range(60, 71)} | {6.15, 6.25, 6.275, 6.325, 6.35}
    return tuple(sorted(coarse | late, reverse=True))


def design(commit: str) -> dict:
    """Build the on-disk campaign manifest for a specific code revision."""
    return {
        "schema": 1,
        "commit": commit,
        "model_sha256": MODEL_SHA256,
        "method": METHOD,
        "teacher": "packed finite-opacity characteristic transport",
        "box_cMpc": 256,
        "HII_DIM": 128,
        "DIM": 384,
        "directions": 96,
        "doses": 32,
        "redshifts": list(redshifts()),
        "control_seeds": list(CONTROL_SEEDS),
        "seeds": list(seeds()),
        "expected_pairs": len(redshifts()) * len(seeds()),
        "core_xHI_strictly_above": 0.9,
        "min_precision_and_recall": 0.95,
        "low_k_shells": 8,
        "max_raw_and_normalized_power_fractional_error": 0.05,
        "relative_ledger_tolerance": 1e-10,
    }
