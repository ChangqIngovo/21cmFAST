"""Fit the native-input neutral field and photon budget heads from labelled training manifests."""

import argparse
import hashlib
import importlib
import json
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from . import island_distilled_data as data
from . import island_distilled_emulator as emulator
from . import island_learned_inventory as inventory


def _fit_field(name: str):
    return importlib.import_module("." + emulator._FIELDS[name], __package__).fit


def _selected(
    paths: Sequence[Path], digests: dict[Path, str], excluded: set[int]
) -> Iterator[dict]:
    for path in paths:
        for row in data.iter_training(path, expected_sha256=digests[path]):
            if int(row["seed"]) not in excluded:
                yield row


def fit_manifests(
    calibration: Sequence[Path],
    *,
    field_only: Sequence[Path] = (),
    exclude_seeds: Iterable[int] = (),
    field_name: str = "distilled",
) -> dict:
    """Fit and package both heads, keeping optional spatial pretraining out of inventory labels.

    Parameters
    ----------
    calibration
        Manifests of co-registered native fields, neutral targets and photon inventories.
    field_only
        Additional labelled fields used solely to learn the spatial distribution.
    exclude_seeds
        Development or held-out seeds to omit from *both* fits.
    field_name
        The learned field architecture, either distilled or local.
    """
    excluded = set(map(int, exclude_seeds))
    if field_name not in emulator._FIELDS:
        raise ValueError("Unknown field architecture")
    paths = [Path(p) for p in (*calibration, *field_only)]
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Training and field-only manifests must be distinct")
    seeds, counts, receipts = [set(), set()], [0, 0], []
    consumed = set()
    digests = {}
    for i, path in enumerate(paths):
        raw = path.read_bytes()
        records = json.loads(raw)["records"]
        digests[path] = hashlib.sha256(raw).hexdigest()
        group = int(i >= len(calibration))
        for row in records:
            seed = int(row["seed"])
            if seed in excluded:
                continue
            if row["sha256"] in consumed:
                raise ValueError("Duplicate labelled record across training manifests")
            consumed.add(row["sha256"])
            seeds[group].add(seed)
            counts[group] += 1
        receipts.append(
            {
                "sha256": digests[path],
                "field_only": bool(group),
            }
        )
    if not seeds[0]:
        raise ValueError("No calibration records remain in the training split")

    def field_samples() -> Iterator[tuple]:
        for r in _selected(paths, digests, excluded):
            yield (
                int(r["seed"]),
                r["s"],
                r["c"],
                r["xhi"],
                float(r["redshift"]),
                float(r["box_len"]),
                int(r["periods"]),
            )

    def inventory_samples() -> Iterator[dict]:
        for r in _selected(paths[: len(calibration)], digests, excluded):
            yield {**r, "unabsorbed_per_H": float(r["reserve_per_H"])}

    spatial = _fit_field(field_name)(
        field_samples(), training_seeds=sorted(seeds[0] | seeds[1])
    )
    budget = inventory.fit(inventory_samples(), training_seeds=sorted(seeds[0]))
    history = {
        "manifests": receipts,
        "calibration_rows": counts[0],
        "field_only_rows": counts[1],
        "inventory_training_seeds": sorted(seeds[0]),
        "field_training_seeds": sorted(seeds[0] | seeds[1]),
        "excluded_seeds": sorted(excluded),
    }
    return emulator.package_model(
        spatial, budget, field_name=field_name, training=history
    )


def main(argv: list[str] | None = None) -> None:
    """Train a checkpoint whose prediction command requires only source and capacity grids."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", nargs="+", type=Path, required=True)
    parser.add_argument("--field-only", nargs="*", type=Path, default=[])
    parser.add_argument("--exclude-seeds", nargs="*", type=int, default=[])
    parser.add_argument("--field", choices=tuple(emulator._FIELDS), default="distilled")
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args(argv)
    model = fit_manifests(
        a.calibration,
        field_only=a.field_only,
        exclude_seeds=a.exclude_seeds,
        field_name=a.field,
    )
    emulator.save(a.output, model)


if __name__ == "__main__":
    main()
