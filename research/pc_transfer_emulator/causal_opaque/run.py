"""Apply sparse causal opaque transfer and a separately fitted correction."""
import argparse
import ctypes
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from research.pc_analytic_emulator.late_candidate import local_bound
from research.pc_transfer_emulator import source_limited, transport
from research.pc_transfer_emulator.validated import run as validated


@lru_cache(maxsize=1)
def _kernel():
    with TemporaryDirectory() as tmp:
        lib = Path(tmp)/"opaque.so"
        subprocess.run([os.environ.get("CXX", "g++"), "-O3", "-std=c++17", "-shared", "-fPIC",
                        str(Path(__file__).with_name("stream.cpp")), "-o", str(lib)], check=True)
        kernel = ctypes.CDLL(str(lib)).ordered_opaque
    kernel.argtypes = [ctypes.c_int]*2 + [ctypes.c_void_p]*8
    kernel.restype = ctypes.c_int
    return kernel


@lru_cache(maxsize=4)
def _events(n):
    starts, offsets, rank, weights = transport._geometry(n)
    direction = np.repeat(np.arange(96), np.diff(starts))
    origin = np.zeros(len(offsets), dtype=np.int32)
    escape = np.zeros_like(origin)
    origin[starts[:-1]] = 1
    escape[starts[1:]-1] = 1
    # Equal-distance faces are accumulated into shared receivers before any is absorbed.
    order = np.argsort(rank, kind="stable")
    faces = np.ascontiguousarray(np.column_stack((direction, offsets, origin, escape))[order], dtype=np.int32)
    events = np.asarray(np.r_[0, np.cumsum(np.bincount(rank))], dtype=np.int32)
    return events, faces, weights


def predict(model, source, capacity, z, *, box, backend="stream", threads=1):
    s, c = (np.ascontiguousarray(a, dtype=np.float64) for a in (source, capacity))
    direct = source_limited.predict(s,c,z,box_len=box)
    if len(c) not in (8,16,32,64,128) or model.get("schema") != "ordered-exposure-1":
        raise ValueError("Expected a power-of-two cubic grid from 8 to 128 and an ordered exposure readout")
    if backend not in ("packed","stream") or (backend=="stream" and threads!=1):
        raise ValueError("Use packed for multiple workers, or stream for one worker")
    if direct is not None:
        field, reserve = direct
        return field, reserve, field.copy(), None
    if backend=="packed":
        from . import packed
        front, _, signed=packed.features(s,c,threads)
        field,reserve=transport.readout(model,front,s,c,z,local_bound(s,c,z,box),box_len=box)
        return field,reserve,front,signed
    starts, faces, weights = _events(len(c))
    absorbed = np.zeros_like(c)
    diag = np.zeros(3, dtype=np.float64)
    events = np.zeros(1, dtype=np.int32)
    inputs = (starts, faces, weights, s, c, absorbed, diag, events)
    rc = _kernel()(len(c),len(starts)-1,*[a.ctypes.data for a in inputs])
    if rc or not np.isfinite(diag).all() or abs(diag[2]) > 1.e-5:
        raise ValueError(f"Invalid sparse transport result (code {rc}, residual {diag[2]})")
    front = 1. - absorbed / c
    field, reserve = transport.readout(model,front,s,c,z,local_bound(s,c,z,box),box_len=box)
    return field, reserve, front, float(diag[2])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native", type=Path, required=True)
    cli.add_argument("--z", type=float, required=True)
    cli.add_argument("--box", type=float, required=True)
    cli.add_argument("--backend", choices=["stream","packed"], default="stream")
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--model", type=Path, default=validated.HERE/"l64_model.json")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    with np.load(args.native,allow_pickle=False) as f:
        p, r, front, ledger = predict(json.loads(args.model.read_text()), f["s"], f["c"], args.z, box=args.box,backend=args.backend,threads=args.threads)
    validated.archive(args.output, p=p, reserve=r, front=front, front_signed_ledger=ledger or 0.)


if __name__ == "__main__":
    main()
