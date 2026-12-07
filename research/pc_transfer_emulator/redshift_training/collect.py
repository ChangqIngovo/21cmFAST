"""Record real finite-opacity teacher interactions from native coeval archives."""
import argparse
import ctypes
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np

from research.pc_analytic import packed_reference
from research.pc_matched.rt import MPC_CM
from research.pc_transfer_emulator.causal_opaque import packed
from research.pc_transfer_emulator.gadi_campaign.protocol import redshifts
from research.pc_transfer_emulator.native_replay.replay import digest

HOOK = Path(__file__).with_name("interactions.cpp")


def correction(t):
    """Exact F(t) for the teacher identity k*(m-absorbed) = log1p(t)."""
    t = np.asarray(t, dtype=np.longdouble)
    result = np.empty_like(t)
    small = t < 1.e-3
    u = t[small]
    result[small] = 0.5 + u * (-1/3 + u * (0.25 + u * (-0.2 + u/6)))
    u = t[~small]
    result[~small] = (u - np.log1p(u)) / (u*u)
    return result.astype(np.float64)


def sample_fields(source, capacity, *, box, z, seed, threads):
    if not 1 <= threads <= 32 or not np.isfinite(box) or box <= 0:
        raise ValueError("Expected a positive box and 1 to 32 threads")
    lib = packed.compile_kernel(HOOK)
    lib.sample_begin.argtypes = [ctypes.c_int, ctypes.c_uint64]
    lib.sample_begin.restype = None
    lib.sample_capacity.argtypes = []
    lib.sample_capacity.restype = ctypes.c_int
    lib.sample_finish.argtypes = [ctypes.c_void_p] * 3
    lib.sample_finish.restype = ctypes.c_int
    salt = int.from_bytes(hashlib.sha256(f"{seed}/{z:g}".encode()).digest()[:8], "little")
    lib.sample_begin(threads, salt)
    k = (packed_reference.CAMPAIGN_SIGMA * packed_reference.CAMPAIGN_NH
         * (1 + z)**2 * (box / len(capacity) * MPC_CM))
    field, _, ledger = packed.propagate(source, capacity, lib, opacity=k, threads=threads)
    t = np.empty(lib.sample_capacity(), dtype=np.float64)
    keys = np.empty(len(t), dtype=np.uint64)
    counts = np.zeros(2, dtype=np.uint64)
    n = lib.sample_finish(t.ctypes.data, keys.ctypes.data, counts.ctypes.data)
    if not 0 <= n <= min(len(t), int(counts[1])) or counts[1] > counts[0]:
        raise ValueError("Inconsistent teacher interaction counts")
    values = t[:n]
    data = dict(t=values, correction=correction(values), priority=keys[:n],
                crossings=counts[0], eligible=counts[1], relative_ledger=abs(ledger))
    return field, data


def implementation_id():
    teacher = Path(packed_reference.__file__).with_suffix(".cpp")
    files = [Path(__file__), HOOK, teacher, teacher.with_name("transport_kernel.cpp")]
    return hashlib.sha256("".join(digest(p) for p in files).encode()).hexdigest()


def collect(native, output, *, seed, epochs, box, threads):
    from research.pc_transfer_emulator.validated.run import archive

    manifest = json.loads((native / "native_run.json").read_text())
    identity = manifest["identity"]
    if identity["seed"] != seed or identity["geometry"]["box_len"] != box:
        raise ValueError(f"Native run does not match seed {seed} and box {box}")
    impl = implementation_id()
    output.mkdir(parents=True, exist_ok=True)
    for z in epochs:
        src = native / f"z{z:g}.npz"
        receipt = json.loads(src.with_suffix(".json").read_text())
        src_hash = digest(src)
        if (receipt["identity"] != identity or receipt["z"] != z
                or receipt["initial_density_sha256"] != manifest["initial_density_sha256"]
                or receipt["archive_sha256"] != src_hash):
            raise ValueError(f"Unverified native snapshot at {src}")
        out = output / src.name
        metadata = dict(seed=seed, z=z, box=box, native_sha256=src_hash, collector_sha256=impl)
        with out.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if out.exists():
                with np.load(out, allow_pickle=False) as saved:
                    if any(saved[k].item() != v for k, v in metadata.items()):
                        raise ValueError(f"Saved interactions have a different provenance at {out}")
                    for key in ("t", "correction", "priority"):
                        if saved[key].ndim != 1 or len(saved[key]) != saved["sample_count"].item():
                            raise ValueError(f"Incomplete interaction archive at {out}")
                continue
            with np.load(src, allow_pickle=False) as fields:
                s, c = fields["s"], fields["c"]
            if c.shape != (identity["geometry"]["dimension"],)*3:
                raise ValueError(f"Native grid dimension disagrees with receipt at {src}")
            _, data = sample_fields(s, c, box=box, z=z, seed=seed, threads=threads)
            archive(out, **metadata, **data, sample_count=len(data["t"]))
            print(f"seed={seed} z={z:g} eligible={data['eligible']} "
                  f"kept={len(data['t'])} crossings={data['crossings']}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--box", type=float, default=256.)
    cli.add_argument("--threads", type=int, default=32)
    cli.add_argument("--redshifts", nargs="+", type=float, default=redshifts())
    args = cli.parse_args()
    if len(set(args.redshifts)) != len(args.redshifts) or set(args.redshifts) - set(redshifts()):
        cli.error("Supply distinct redshifts from the ensemble protocol")
    collect(args.native, args.output, seed=args.seed, epochs=args.redshifts,
            box=args.box, threads=args.threads)


if __name__ == "__main__":
    main()
