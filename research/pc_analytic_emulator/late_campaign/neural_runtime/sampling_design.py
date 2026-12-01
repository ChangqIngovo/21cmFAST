"""Nested training sets for the fixed 256 cMpc development experiment."""

BASE_SEEDS = (77011, 77012, 77013)
EXTRA_TRAIN_SEEDS = (77014, 77015, 77016, 77017, 77018, 77019, 77020, 77022, 77023)
DEV_SEED = 88231
SIZES = (3, 6, 12)
IN_SAMPLE_Z = (6.5, 6.4, 6.25, 6.1)


def training_seeds(size):
    """Return the prespecified seeds in the same order at every training size."""
    if size not in SIZES:
        raise ValueError(f"Unsupported training size {size}, expected one of {SIZES}")
    return (BASE_SEEDS + EXTRA_TRAIN_SEEDS)[:size]
