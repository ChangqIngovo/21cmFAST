"""Offline, registered finite-exposure labels for a native-input learned field trajectory."""

import fcntl
import hashlib
import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from . import island_sparse_pulse_audit as sparse

STAGES = (0, 4, 8, 12, 16, 20, 24, 28, 30, 31, 32)


def sparse_trajectory(
    source: np.ndarray,
    capacity: np.ndarray,
    *,
    redshift: float,
    box_len: float,
    periods: int = 8,
    directions: int = 1536,
    stages: Sequence[int] = STAGES,
    memory_mib: int = 512,
) -> dict:
    """Save independent 32-dose training states while advancing each pulse exactly once."""
    s0, c0 = sparse._inputs(source, capacity, redshift, box_len)
    periods = sparse.checked_periods(periods)
    stops = tuple(stages)
    if (
        not stops
        or stops[0] != 0
        or stops[-1] != 32
        or any(type(x) is not int for x in stops)
        or tuple(sorted(set(stops))) != stops
        or directions not in (96, 384, 1536)
        or type(memory_mib) is not int
        or not 1 <= memory_mib < 2**44
    ):
        raise ValueError(
            "Expected increasing exposure steps from 0 to 32 and a supported geometry"
        )
    n = len(c0)
    fixed_bytes = (
        52 * directions * (3 * (n * periods // 2) + 3) + 156 * s0.size + (2 << 20)
    )
    packet_limit = (memory_mib << 20) - fixed_bytes - len(stops) * c0.nbytes
    if packet_limit <= 0:
        raise MemoryError("Training trajectory storage exceeds the memory budget")
    geometry = sparse._geometry(n, periods, directions)
    norm = c0.mean()
    s = np.ascontiguousarray(s0 / norm)
    c = np.ascontiguousarray(c0 / norm)
    xhi = np.empty((len(stops), *c.shape), dtype=np.float64)
    xhi[0] = 1.0
    neutral, flux = c.copy(), np.zeros(2)
    history = np.zeros((3, 32))
    depth = sparse.OPACITY_PREFACTOR * (1.0 + redshift) ** 2 * box_len / n
    for j, stop in enumerate(stops[1:], 1):
        sparse._advance(
            geometry,
            directions,
            32,
            stops[j - 1],
            stop,
            packet_limit,
            depth,
            s,
            c,
            neutral,
            flux,
            history,
        )
        np.divide(neutral, c, out=xhi[j])
    b = np.r_[0.0, history[:2].sum(axis=0)][np.asarray(stops)]
    return {
        "s": s0,
        "c": c0,
        "stages": np.asarray(stops),
        "xhi_stages": xhi,
        "unabsorbed_per_H": b,
        "redshift": redshift,
        "box_len": box_len,
        "periods": periods,
        "directions": directions,
        "doses": 32,
        "fidelity": "sparse_finite_pulse",
    }


def native_trajectory(
    source: np.ndarray,
    capacity: np.ndarray,
    *,
    redshift: float,
    box_len: float,
    work: Path,
    periods: int = 8,
    directions: int = 1536,
    threads: int = 1,
) -> dict:
    """Generate the registered intermediate exposures with the folded native teacher.

    The work directory is dedicated to these inputs, geometry and list of retained
    exposures. Retries authenticate their starting point and every prefix.
    """
    from . import final_teacher_check as teacher

    s, c = sparse._inputs(source, capacity, redshift, box_len)
    periods = sparse.checked_periods(periods)
    if directions not in (96, 384, 1536) or type(threads) is not int or threads < 1:
        raise ValueError(
            "Expected supported native quadrature and at least one worker thread"
        )
    ident = {
        "method": "native-pulse-training-v1",
        "s": teacher._digest(s),
        "c": teacher._digest(c),
        "redshift": redshift,
        "box_len": box_len,
        "periods": periods,
        "directions": directions,
        "stages": list(STAGES),
        "native_kernel": teacher.solver.build_identity(source_cube_periods=periods),
        "driver_sha256": _file_digest(Path(teacher.__file__)),
    }
    work.mkdir(parents=True, exist_ok=True)
    xs = np.ones((len(STAGES), *c.shape))
    budget = np.zeros(len(STAGES))
    if np.any(s):
        with (work / "trajectory.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            x, info = teacher._solve_doses(
                s,
                c,
                redshift,
                box_len,
                (periods, directions, 32),
                threads,
                work,
                ident,
                folded=True,
                retain_doses=STAGES[1:-1],
            )
            for i, stage in enumerate(STAGES[1:-1], 1):
                path = work / "prefix" / f"dose{stage:02d}.npz"
                with np.load(path, allow_pickle=False) as cp:
                    state = json.loads(str(cp["state"]))
                    ions = cp["ions"]
                seal = state.pop("checksum")
                if (
                    seal != teacher._checksum(state)
                    or state["identity"] != ident
                    or state["completed"] != stage
                    or state["ions_sha256"] != teacher._digest(ions)
                ):
                    raise ValueError(f"Inconsistent native exposure checkpoint: {path}")
                xs[i] = 1 - ions / c
                budget[i] = (state["escaped"] + state["pending"]) / c.sum(
                    dtype=np.longdouble
                )
            xs[-1] = x
            budget[-1] = info["boundary_per_H"] + info["pending_per_H"]
    return {
        "s": s,
        "c": c,
        "stages": np.array(STAGES),
        "xhi_stages": xs,
        "unabsorbed_per_H": budget,
        "redshift": redshift,
        "box_len": box_len,
        "periods": periods,
        "directions": directions,
        "doses": 32,
        "fidelity": "native_finite_pulse",
    }


def gadi_training_trajectory(study: Path, work: Path, seed: int, arm: str) -> dict:
    """Read a signed native Gadi training trajectory including its actual available prefix doses."""
    from . import island_v3_gadi_data as data

    if seed not in data.SPLITS["train"] or arm not in data.ARMS:
        raise ValueError(
            "Gadi trajectory acquisition is restricted to registered training seeds"
        )
    native, sha, ic = data.inputs(study, work, seed, data.LATE, arm)
    s, c = native["s"], native["c"]
    fine, unabsorbed = data.reference(
        study, work, seed, data.LATE, arm, 1536, native, sha, ic
    )
    labels = [(0, np.ones_like(c, dtype=np.float64), 0.0)]
    labels.extend(
        data.training_prefixes(work, seed, arm, s, c, sha, ic, available_only=True)
    )
    labels.append((32, fine, float(unabsorbed / c.sum(dtype=np.longdouble))))
    doses, fields, reserves = zip(*labels, strict=True)
    return {
        "s": s,
        "c": c,
        "seed": seed,
        "arm": arm,
        "stages": np.array(doses),
        "xhi_stages": np.stack(fields),
        "unabsorbed_per_H": np.array(reserves),
        "redshift": data.LATE,
        "box_len": 256.0,
        "periods": 8,
        "directions": 1536,
        "doses": 32,
        "fidelity": "native_finite_pulse",
        "native_sha256": sha,
        "ic_sha256": ic,
    }


def _file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_trajectory(path: Path, *, expected_sha256: str | None = None) -> dict:
    """Load bounded neutral fields and verify each exposure against its emitted photon count."""
    row = {}
    with path.open("rb") as stream:
        if expected_sha256 is not None:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
                raise ValueError(f"Training trajectory checksum differs: {path}")
            stream.seek(0)
        with np.load(stream, allow_pickle=False) as record:
            for key in record.files:
                value = record[key]
                row[key] = value if value.ndim else value.item()
    doses = row["stages"]
    fractions = row["xhi_stages"]
    reserve = row["unabsorbed_per_H"]
    s, c = sparse._inputs(row["s"], row["c"], row["redshift"], row["box_len"])
    if (
        row["doses"] != 32
        or not np.issubdtype(doses.dtype, np.integer)
        or doses.ndim != 1
        or len(doses) < 2
        or doses[0] != 0
        or doses[-1] != 32
        or np.any(np.diff(doses) < 1)
        or fractions.shape != (len(doses), *c.shape)
        or reserve.shape != doses.shape
        or not np.isfinite(reserve).all()
        or reserve.min() < 0
        or reserve[0] != 0
    ):
        raise ValueError(f"Bad trajectory geometry or photon inventory: {path}")
    emitted, atoms = s.sum(dtype=np.longdouble), c.sum(dtype=np.longdouble)
    for i, x in enumerate(fractions):
        if (
            not np.isfinite(x).all()
            or x.min() < 0
            or x.max() > 1
            or (i == 0 and x.min() != 1)
            or (i > 0 and np.max(x - fractions[i - 1]) > 2e-14)
        ):
            raise ValueError(
                f"Invalid or increasing neutral field at exposure {doses[i]}"
            )
        observed = (c * (1 - x)).sum(dtype=np.longdouble) / atoms + reserve[i]
        expected = (doses[i] / 32) * emitted / atoms
        if abs(observed - expected) > 2e-10 * max(1.0, expected):
            raise ValueError(f"Photon inventory disagrees at exposure {doses[i]}")
    return row


def build_manifest(root: Path) -> Path:
    """Index verified trajectory NPZs in the records directory by content and native-field seed."""
    from research.pc_transfer_emulator.validated.run import write

    files = sorted((root / "records").glob("*.npz"))
    if not files:
        raise ValueError("No trajectory records available")
    rows = []
    for path in files:
        checksum = _file_digest(path)
        row = read_trajectory(path, expected_sha256=checksum)
        rows.append(
            {
                "file": path.name,
                "seed": row["seed"],
                "arm": row["arm"],
                "redshift": row["redshift"],
                "periods": row["periods"],
                "directions": row["directions"],
                "fidelity": row["fidelity"],
                "sha256": checksum,
            }
        )
    path = root / "manifest.json"
    write(path, {"schema": "finite-exposure-trajectory-training-v1", "rows": rows})
    return path


def iter_training(
    path: Path, *, training_seeds: Sequence[int], expected_sha256: str | None = None
) -> Iterator[dict]:
    """Stream authenticated trajectory examples after checking the entire allowed training split."""
    raw = path.read_bytes()
    if (
        expected_sha256 is not None
        and hashlib.sha256(raw).hexdigest() != expected_sha256
    ):
        raise ValueError("Unexpected trajectory manifest checksum")
    index = json.loads(raw)
    if index.get("schema") != "finite-exposure-trajectory-training-v1" or not index.get(
        "rows"
    ):
        raise ValueError("Unexpected trajectory manifest")
    entries = index["rows"]
    allowed = set(training_seeds)
    names = [r["file"] for r in entries]
    if (
        any(r["seed"] not in allowed for r in entries)
        or len(names) != len(set(names))
        or any(Path(s).name != s or Path(s).suffix != ".npz" for s in names)
    ):
        raise ValueError(
            "Invalid records or seeds outside the registered training split"
        )
    for entry in entries:
        row = read_trajectory(
            path.parent / "records" / entry["file"], expected_sha256=entry["sha256"]
        )
        if any(
            row[k] != entry[k]
            for k in ("seed", "arm", "redshift", "periods", "directions", "fidelity")
        ):
            raise ValueError("Trajectory metadata differs from manifest")
        yield row


def main(argv: list[str] | None = None) -> None:
    """Export labelled intermediate training fields from a native NPZ or registered Gadi teacher."""
    import argparse

    from research.pc_transfer_emulator.validated.run import archive

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for name in ("sparse", "native"):
        generate = commands.add_parser(
            name, help=f"Generate {name} finite-pulse training labels"
        )
        generate.add_argument(
            "--input", type=Path, required=True, help="NPZ with s and c arrays"
        )
        generate.add_argument("--output", type=Path, required=True)
        generate.add_argument("--seed", type=int, required=True)
        generate.add_argument("--arm", required=True)
        generate.add_argument("--redshift", type=float, required=True)
        generate.add_argument("--box-len", type=float, required=True)
        generate.add_argument("--periods", type=int, default=8)
        generate.add_argument(
            "--directions", type=int, choices=(96, 384, 1536), default=1536
        )
        if name == "sparse":
            generate.add_argument("--memory-mib", type=int, default=512)
        else:
            generate.add_argument("--work", type=Path, required=True)
            generate.add_argument("--threads", type=int, default=1)
    gadi = commands.add_parser(
        "gadi", help="Verify existing signed native 1536-direction training labels"
    )
    gadi.add_argument("--study", type=Path, required=True)
    gadi.add_argument("--work", type=Path, required=True)
    gadi.add_argument("--output", type=Path, required=True)
    gadi.add_argument("--seed", type=int, required=True)
    gadi.add_argument("--arm", required=True)
    index = commands.add_parser(
        "index", help="Authenticate a directory of training trajectory NPZs"
    )
    index.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "index":
        build_manifest(args.root)
        return
    if args.mode in ("sparse", "native"):
        if args.input.resolve() == args.output.resolve():
            parser.error("Input and output must be different files")
        with np.load(args.input, allow_pickle=False) as arrays:
            if {"s", "c"} <= set(arrays.files):
                source, capacity = arrays["s"], arrays["c"]
            else:
                source, capacity = arrays["source"], arrays["capacity"]
        options = {
            "redshift": args.redshift,
            "box_len": args.box_len,
            "periods": args.periods,
            "directions": args.directions,
        }
        if args.mode == "sparse":
            row = sparse_trajectory(
                source, capacity, **options, memory_mib=args.memory_mib
            )
        else:
            row = native_trajectory(
                source, capacity, **options, work=args.work, threads=args.threads
            )
        row.update(seed=args.seed, arm=args.arm)
    else:
        row = gadi_training_trajectory(args.study, args.work, args.seed, args.arm)
    archive(args.output, **row)


if __name__ == "__main__":
    main()
