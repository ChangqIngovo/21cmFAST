"""Run the fixed-fluence pulse model on a native NPZ and write one xHI cube per forecast."""

import argparse
import fcntl
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.validated.run import archive, write

from . import island_monotone_pulse as model
from .final_teacher_check import _checksum, _digest
from .island_transport_surrogate import checked_periods


def _file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save(path, body):
    write(path, {**body, "sha256": _checksum(body)})


def _load(path):
    body = json.loads(path.read_text())
    if body.pop("sha256") != _checksum(body):
        raise ValueError(f"Damaged forecast manifest at {path}")
    return body


def run(args):
    """Read the native fields once and bound the simultaneous output-cube count."""
    periods = [checked_periods(p) for p in args.periods]
    if len(set(periods)) != len(periods):
        raise ValueError("Each requested path length must occur once")
    if not all(np.isfinite(v) and v >= 0 for v in args.scales):
        raise ValueError("Supply finite nonnegative source multipliers")
    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    with np.load(args.input, allow_pickle=False) as data:
        if {"s", "c"} <= set(data.files):
            keys = ("s", "c")
        elif {"source", "capacity"} <= set(data.files):
            keys = ("source", "capacity")
        else:
            raise ValueError(
                "Native input must contain either (s,c) or (source,capacity)"
            )
        s, c = model._inputs(data[keys[0]], data[keys[1]], args.redshift, args.box_len)

    # The API itself shares the entire trajectory across this batch. At high
    # resolution, retain at most 64 MiB of output cubes by default. Wider
    # sweeps can explicitly trade extra memory for fewer independent traces.
    cap = args.batch_size or max(1, (64 << 20) // c.nbytes)
    batch_size = min(len(args.scales), cap)
    sources = [
        Path(__file__),
        Path(model.__file__),
        Path(model.sparse.__file__),
        Path(model.sparse.__file__).with_suffix(".cpp"),
    ]
    request = {
        "schema": "native-fixed-fluence-forecast-v1",
        "input_sha256": _file_sha(args.input),
        "source_sha256": _digest(s),
        "capacity_sha256": _digest(c),
        "native_keys": list(keys),
        "native_shape": list(c.shape),
        "redshift": args.redshift,
        "box_len_cMpc": args.box_len,
        "periods": periods,
        "directions": args.directions,
        "source_multipliers": args.scales,
        "training_pivot_per_H": model.TRAINING_PIVOT,
        "pulses_per_pivot": model.PULSES_PER_PIVOT,
        "batch_size": batch_size,
        "sources_sha256": {p.name: _file_sha(p) for p in sources},
    }
    request_sha = _checksum(request)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    with (root / "forecast.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        request_path = root / "request.json"
        if request_path.exists():
            if _load(request_path) != request:
                raise ValueError("Output directory belongs to a different forecast")
        else:
            if any(p.name != "forecast.lock" for p in root.iterdir()):
                raise ValueError("Choose an empty output directory for a new forecast")
            _save(request_path, request)
        final = root / "result.json"
        if final.exists():
            receipt = _load(final)
            if receipt["request_sha256"] != request_sha or any(
                _file_sha(root / row["file"]) != row["file_sha256"]
                for row in receipt["forecasts"]
            ):
                raise ValueError("Output forecast checksum failed")
            return final

        rows = []
        for periods_for_path in periods:
            for start in range(0, len(args.scales), batch_size):
                batch = args.scales[start : start + batch_size]
                checkpoint = None
                if args.checkpoint_dir is not None:
                    checkpoint = (
                        args.checkpoint_dir
                        / request_sha
                        / f"p{periods_for_path}_batch{start:05d}.npz"
                    )
                outputs = model.predict_scales(
                    s,
                    c,
                    batch,
                    redshift=args.redshift,
                    box_len=args.box_len,
                    periods=periods_for_path,
                    directions=args.directions,
                    memory_mib=args.memory_mib,
                    checkpoint=checkpoint,
                )
                for index, (scale, forecast) in enumerate(
                    zip(batch, outputs, strict=True), start
                ):
                    cube = forecast.pop("xHI")
                    relpath = f"p{periods_for_path}_scale{index:05d}.npz"
                    path = root / relpath
                    archive(path, xHI=cube)
                    rows.append(
                        {
                            "periods": periods_for_path,
                            "source_multiplier": scale,
                            "file": relpath,
                            "file_sha256": _file_sha(path),
                            "xHI_sha256": _digest(cube),
                            **forecast,
                        }
                    )
                    del cube
                del outputs
        _save(final, {"request_sha256": request_sha, "forecasts": rows})
        return final


def main(argv=None):
    """Run the requested forecasts and print the verified result manifest path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Native NPZ with s,c or source,capacity",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory for separate xHI cubes and signed manifests",
    )
    parser.add_argument("--redshift", type=float, required=True)
    parser.add_argument(
        "--box-len", type=float, required=True, help="Box length in cMpc"
    )
    parser.add_argument(
        "--periods",
        nargs="+",
        type=int,
        default=[8],
        help="Path lengths in periodic boxes",
    )
    parser.add_argument(
        "--scales",
        nargs="+",
        type=float,
        default=[1.0],
        help="Source amplitude multipliers",
    )
    parser.add_argument("--directions", type=int, choices=(96, 384, 1536), default=1536)
    parser.add_argument(
        "--memory-mib",
        type=int,
        default=1024,
        help="Per-trajectory kernel/working-array budget",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Maximum scales sharing one trace (default uses up to 64 MiB of output cubes)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Store and resume per-pulse checkpoints below this directory",
    )
    result = run(parser.parse_args(argv))
    sys.stdout.write(f"{result}\n")


if __name__ == "__main__":
    main()
