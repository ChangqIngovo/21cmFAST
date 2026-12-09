"""Publish and reuse complete native angular features by their numerical inputs."""
import fcntl
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from research.pc_analytic_emulator.exposure_features import _offsets


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=8)
def _geometry_version(n):
    # Include the actual quadrature arrays rather than a module or release label.
    root = Path(__file__).parent
    checksum = hashlib.sha256()
    for name in ("encoder.py", "native_angle.cpp", "native_angle_prefix.hpp"):
        checksum.update((root / name).read_bytes())
    for value in _offsets(n, 96):
        checksum.update(np.ascontiguousarray(value))
    return checksum.hexdigest()


def cached(root, source, capacity, depth, gains, onset, build):
    source, capacity = np.asarray(source), np.asarray(capacity)
    if (source.ndim != 3 or source.shape != capacity.shape or len(set(source.shape)) != 1
            or not 8 <= len(source) <= 128 or source.dtype.kind not in "fiu"
            or capacity.dtype.kind not in "fiu" or type(depth) is not int or not 1 <= depth <= 1024):
        raise ValueError("Expected aligned real cubic native fields and a positive exposure depth")
    if len(gains) != 2 or not np.isfinite(gains).all() or min(gains) <= 0:
        raise ValueError("Expected two positive exposure gains")
    arrays = [source, capacity]
    if onset is not None:
        onset = np.asarray(onset)
        if onset.shape != source.shape or onset.dtype.kind not in "fiu":
            raise ValueError("Invalid native initial onset")
        arrays.append(onset)
    checksum = hashlib.sha256()
    for a in arrays:
        checksum.update(a.dtype.str.encode())
        checksum.update(np.ascontiguousarray(a))
    identity = dict(native_arrays=checksum.hexdigest(), n=len(source), depth=depth,
                    gains=list(map(float,gains)), warm_start=onset is not None,
                    implementation=_geometry_version(len(source)))
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    dest = root / key
    with (root / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.is_dir():
            with TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp) / "complete"
                stage.mkdir()
                started = time.perf_counter()
                *arrays, tail = build()
                kernel_seconds = time.perf_counter() - started
                values = np.lib.format.open_memmap(stage / "fields.npy", "w+", np.float64,
                                                    shape=(4 * source.size + 1,))
                for i, value in enumerate(arrays):
                    values[i*source.size:(i+1)*source.size] = value.ravel()
                values[-1] = tail
                values.flush()
                del values
                receipt = dict(inputs=identity, sha256=_sha(stage / "fields.npy"))
                (stage / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))
                stage.rename(dest)
                print(f"Computed native angular exposure n={len(source)} depth={depth} "
                      f"warm_start={onset is not None} wall={kernel_seconds:.2f}s", flush=True)
        seal = json.loads((dest / "receipt.json").read_text())
        path = dest / "fields.npy"
        if seal["inputs"] != identity or seal["sha256"] != _sha(path):
            raise ValueError(f"Native angular feature cache failed its checksum: {dest}")
        data = np.load(path, mmap_mode="r", allow_pickle=False)
    cubes = data[:-1].reshape((4, *source.shape))
    return (*cubes, float(data[-1]))
