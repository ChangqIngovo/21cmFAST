"""Build development-only training pairs for a native-input, transport-free emulator.

The sparse calculation is an offline training target. No solver is needed to load
these records or to execute a trained emulator. Prefix records retain their
actual emission-step count and are distinct from an equal-32-step reference.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.validated.run import archive, write

from . import island_multifidelity_data as native16
from . import island_pilot as pilot
from . import island_v3_epochs as epochs


def store(
    root,
    s,
    c,
    xhi,
    reserve_per_H,
    *,
    seed,
    arm,
    redshift,
    box_len,
    periods,
    doses,
    directions,
    fidelity,
):
    """Verify bounds and the independent photon ledger, then atomically save one sample."""
    if (
        s.shape != c.shape
        or s.shape != xhi.shape
        or not all(np.isfinite(a).all() for a in (s, c, xhi))
    ):
        raise ValueError("Mismatched shapes or nonfinite training arrays")
    if c.min() <= 0 or s.min() < 0 or xhi.min() < 0 or xhi.max() > 1:
        raise ValueError("Invalid native inputs or neutral fraction")
    atoms = c.sum(dtype=np.longdouble)
    emitted = s.sum(dtype=np.longdouble) / atoms
    absorbed = np.sum(c * (1 - xhi), dtype=np.longdouble) / atoms
    if (
        not np.isfinite(reserve_per_H)
        or reserve_per_H < 0
        or abs(emitted - absorbed - reserve_per_H) > 2e-10 * max(1.0, emitted)
    ):
        raise ValueError("Training target and global photon inventory disagree")
    filename = f"{seed}_{arm}_z{redshift:g}_p{periods}_d{doses}_{fidelity}.npz"
    path = Path(root) / "records" / filename
    path.parent.mkdir(exist_ok=True, parents=True)
    archive(
        path,
        s=s,
        c=c,
        xhi=xhi,
        reserve_per_H=reserve_per_H,
        seed=seed,
        redshift=redshift,
        box_len=box_len,
        periods=periods,
        directions=directions,
        arm=arm,
        fidelity=fidelity,
        doses=doses,
    )
    return path


def export_native(output, pilot_work=None, epochs_work=None, path_work=None):
    """Export the originally registered training split and the controlled development epoch seed."""
    if pilot_work is not None:
        for seed in native16.TRAIN:
            s, c = pilot._draw(seed)
            for dose in (32, 24, 28, 30, 31):
                xhi, counts = native16._read(pilot_work, seed, 1536, s, c, dose=dose)
                store(
                    output,
                    s * (dose / 32),
                    c,
                    xhi,
                    counts["unabsorbed_per_H"],
                    seed=seed,
                    arm="pilot",
                    redshift=6.5,
                    box_len=32.0,
                    periods=8,
                    directions=1536,
                    doses=dose,
                    fidelity="native" if dose == 32 else "native_prefix",
                )
    if epochs_work is not None:
        seed = epochs.DEVELOPMENT_SEED
        for redshift, _ in epochs.EPOCHS:
            for arm in epochs.ARMS:
                s, c, xhi, _, reserve = epochs.read(
                    epochs_work, redshift, arm, seed=seed
                )
                store(
                    output,
                    s,
                    c,
                    xhi,
                    reserve / c.sum(),
                    seed=seed,
                    arm=arm,
                    redshift=redshift,
                    box_len=epochs.BOX,
                    periods=8,
                    directions=1536,
                    doses=32,
                    fidelity="native",
                )

    if path_work is not None:
        from . import island_teacher_path_audit as paths

        seed = 94788029
        for arm in epochs.ARMS:
            s, c = epochs.native(6.5, arm, seed)
            for periods in (8, 12, 16):
                path = (
                    path_work
                    / f"seed{seed}"
                    / arm
                    / f"path{periods}"
                    / "checkpoint.npz"
                )
                identity = {
                    "seed": seed,
                    "arm": arm,
                    "redshift": 6.5,
                    "box": epochs.BOX,
                    "directions": 1536,
                    "periods": periods,
                    "doses": 32,
                    "source_sha256": paths.teacher._digest(s),
                    "capacity_sha256": paths.teacher._digest(c),
                    "purpose": "additional development draw",
                }
                xhi, inventory = paths._state(path, s, c, identity)
                store(
                    output,
                    s,
                    c,
                    xhi,
                    (inventory["escaped"] + inventory["pending"]) / c.sum(),
                    seed=seed,
                    arm=arm,
                    redshift=6.5,
                    box_len=epochs.BOX,
                    periods=periods,
                    directions=1536,
                    doses=32,
                    fidelity="native",
                )


def development_case(index):
    """An indexed, deterministic seed list disjoint from the pilot evaluation splits."""
    if not 0 <= index < 96:
        raise ValueError("Development index must lie in [0, 95]")
    seed = 97842001 + 37 * index
    s, c = pilot._draw(seed)
    if index < 48:
        redshift, yield_per_H, periods = 6.5, 0.87, 8
    elif index < 72:
        redshift, yield_per_H = epochs.EPOCHS[(index - 48) % len(epochs.EPOCHS)]
        periods = 8
    else:
        redshift = 6.5
        yield_per_H = (0.78, 0.87, 0.93, 1.03)[index % 4]
        periods = (8, 12, 16)[(index - 72) // 4 % 3]
    return seed, s * (yield_per_H / 0.87), c, redshift, periods


def _sparse_label(output, seed, arm, s, c, redshift, box_len, periods, directions):
    from .island_sparse_pulse_audit import predict

    fidelity = f"sparse{directions}"
    path = (
        Path(output)
        / "records"
        / f"{seed}_{arm}_z{redshift:g}_p{periods}_d32_{fidelity}.npz"
    )
    if path.is_file():
        with np.load(path, allow_pickle=False) as old:
            if (
                old["fidelity"].item() != fidelity
                or old["box_len"].item() != box_len
                or not np.array_equal(old["s"], s)
                or not np.array_equal(old["c"], c)
            ):
                raise ValueError(f"Training checkpoint has different inputs at {path}")
        return path
    result = predict(
        s,
        c,
        redshift=redshift,
        box_len=box_len,
        periods=periods,
        doses=32,
        directions=directions,
        memory_mib=512,
    )
    return store(
        output,
        s,
        c,
        result["xHI"],
        result["unabsorbed_per_H"][-1],
        seed=seed,
        arm=arm,
        redshift=redshift,
        box_len=box_len,
        periods=periods,
        directions=directions,
        doses=32,
        fidelity=fidelity,
    )


def export_sparse(output, index, directions):
    """Calculate one approximate training label at the query's own 32 equal pulses."""
    seed, s, c, redshift, periods = development_case(index)
    return _sparse_label(
        output, seed, "pilot", s, c, redshift, 32.0, periods, directions
    )


def export_controlled_sparse(output, index, directions):
    """Generate the two controlled source morphologies over 20 independent small training volumes."""
    if not 0 <= index < 120:
        raise ValueError("Controlled development index must lie in [0, 119]")
    seed = 96514031 + 4 * (index // 6)
    arm = epochs.ARMS[index % 6 // 3]
    periods = (8, 12, 16)[index % 3]
    s, c = epochs.native(6.5, arm, seed)
    return _sparse_label(output, seed, arm, s, c, 6.5, epochs.BOX, periods, directions)


def export_front(output, indices, parent_path, calibration, expected_front_sha256):
    """Generate optional bulk pretraining labels using a pinned angular incumbent."""
    from . import island_front_path_model as front
    from . import island_path_forecast as serving

    parent = serving.load_bundle(parent_path)
    model = front.attach(
        parent, calibration, expected_front_sha256=expected_front_sha256
    )
    ratios = (1.0, 1.0, 1.0, 1.0, 0.94, 1.01, 1.035, 0.97, 1.07, 0.88, 1.13, 1.25)
    for index in indices:
        if not 0 <= index < 256:
            raise ValueError("Pretraining index must lie in [0, 255]")
        seed = 98743001 + 23 * index
        s, c = pilot._draw(seed)
        s = s * ratios[index % len(ratios)]
        field, audit = serving.forecast(
            model,
            s,
            c,
            periods=8,
            redshift=6.5,
            box_len=32.0,
            threads=1,
            phase_mode="parent_phase",
        )
        yield store(
            output,
            s,
            c,
            field,
            audit["predicted_unabsorbed"] / c.sum(),
            seed=seed,
            arm="pilot",
            redshift=6.5,
            box_len=32.0,
            periods=8,
            doses=32,
            directions=1536,
            fidelity="front_forecast",
        )


def _file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _table_sha(table):
    data = json.dumps(table, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def build_manifest(root):
    """Freeze the exact records present. Later additions require a new manifest."""
    root = Path(root)
    rows = []
    for path in sorted((root / "records").glob("*.npz")):
        with np.load(path, allow_pickle=False) as record:
            row = {
                name: record[name].item()
                for name in (
                    "seed",
                    "arm",
                    "redshift",
                    "box_len",
                    "periods",
                    "directions",
                    "doses",
                    "fidelity",
                )
            }
        row.update(path=str(path.relative_to(root)), sha256=_file_sha(path))
        rows.append(row)
    if not rows:
        raise ValueError("No training records found")
    manifest = root / "manifest.json"
    write(
        manifest,
        {
            "schema": "pure-emulator-training-v1",
            "records": rows,
            "records_sha256": _table_sha(rows),
        },
    )
    return manifest


def iter_training(manifest_path: Path | str, *, expected_sha256: str | None = None):
    """Verify and stream a pinned list of native inputs and offline labels, one field at a time."""
    manifest_path = Path(manifest_path)
    raw = manifest_path.read_bytes()
    if (
        expected_sha256 is not None
        and hashlib.sha256(raw).hexdigest() != expected_sha256
    ):
        raise ValueError(f"Training manifest changed during fit at {manifest_path}")
    index = json.loads(raw)
    if (
        index.get("schema") != "pure-emulator-training-v1"
        or not index["records"]
        or index["records_sha256"] != _table_sha(index["records"])
    ):
        raise ValueError(f"Invalid training manifest at {manifest_path}")
    seen = set()
    for row in index["records"]:
        relative = Path(row["path"])
        if (
            relative.is_absolute()
            or len(relative.parts) != 2
            or relative.parts[0] != "records"
        ):
            raise ValueError(
                "Training records must be relative to the manifest's records directory"
            )
        if relative in seen:
            raise ValueError(f"Duplicate training record {relative}")
        seen.add(relative)
        path = manifest_path.parent / relative
        if _file_sha(path) != row["sha256"]:
            raise ValueError(f"Changed training record at {path}")
        with np.load(path, allow_pickle=False) as record:
            sample = {key: record[key] for key in ("s", "c", "xhi")}
            for key, value in row.items():
                if key in ("path", "sha256"):
                    continue
                if record[key].item() != value:
                    raise ValueError(f"Incorrect {key} in training manifest at {path}")
                sample[key] = value
            sample["reserve_per_H"] = float(record["reserve_per_H"])
        yield sample


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot-work", type=Path)
    parser.add_argument("--epochs-work", type=Path)
    parser.add_argument("--path-development-work", type=Path)
    parser.add_argument("--sparse-index", type=int, nargs="*", default=[])
    parser.add_argument("--controlled-sparse-index", type=int, nargs="*", default=[])
    parser.add_argument("--front-index", type=int, nargs="*", default=[])
    parser.add_argument("--parent-path", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument(
        "--front-sha256", help="Digest of the angular incumbent calibration receipt"
    )
    parser.add_argument("--directions", type=int, choices=(96, 384, 1536), default=1536)
    parser.add_argument(
        "--manifest", action="store_true", help="Freeze a manifest after exporting"
    )
    args = parser.parse_args()
    export_native(
        args.output, args.pilot_work, args.epochs_work, args.path_development_work
    )
    for index in args.sparse_index:
        print(export_sparse(args.output, index, args.directions), flush=True)
    for index in args.controlled_sparse_index:
        print(export_controlled_sparse(args.output, index, args.directions), flush=True)
    if args.front_index:
        if None in (args.parent_path, args.calibration, args.front_sha256):
            parser.error(
                "--front-index requires --parent-path, --calibration and --front-sha256"
            )
        for path in export_front(
            args.output,
            args.front_index,
            args.parent_path,
            args.calibration,
            args.front_sha256,
        ):
            print(path, flush=True)
    if args.manifest:
        print(build_manifest(args.output), flush=True)
