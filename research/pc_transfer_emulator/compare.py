"""Compare a saved emulator field with its paired native inputs and finite PC reference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import evaluate


def _hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _array(archive, *names):
    for name in names:
        if name in archive:
            return archive[name]
    raise ValueError(f"Expected one of {names} in archive")


def compare(native, teacher, prediction, *, seed, z, box=256.):
    with np.load(native, allow_pickle=False) as f:
        x = _array(f, "x", "native_es_xhi", "native_es_xHI")
        s = _array(f, "s", "source")
        c = _array(f, "c", "capacity")
    with np.load(teacher, allow_pickle=False) as f:
        ref = _array(f, "t", "teacher_xHI")
        for a, keys in ((x, ("x", "native_es_xHI", "native_es_xhi")),
                        (s, ("s", "source")), (c, ("c", "capacity"))):
            if not np.array_equal(a, _array(f, *keys)):
                raise ValueError("Reference and native fields differ")
    with np.load(prediction, allow_pickle=False) as f:
        p = _array(f, "p", "xHI")
        reserve = _array(f, "reserve", "predicted_unabsorbed_photons")
        if reserve.shape != ():
            raise ValueError("Expected one independent photon reserve per volume")
    per_epoch = evaluate.score(x, s, c, ref, p, float(reserve), z, box=box, include_shells=True)
    return dict(seed=seed, dimension=len(c), box_cMpc=box, **per_epoch,
                spatial=evaluate.stage_score(ref, p),
                sha256={k: _hash(path) for k, path in (("native", native), ("teacher", teacher),
                                                      ("prediction", prediction))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("native", "teacher", "prediction"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--z", type=float, required=True)
    parser.add_argument("--box", type=float, default=256.)
    args = parser.parse_args()
    print(json.dumps(compare(**vars(args)), allow_nan=False, indent=2))
