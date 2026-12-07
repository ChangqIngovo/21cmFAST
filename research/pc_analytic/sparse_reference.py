"""Finite PC reference for sparse nonlocal illumination on a source-centred periodic grid."""
import argparse
import ctypes
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from .packed_reference import CAMPAIGN_NH, CAMPAIGN_SIGMA, TOLERANCE
from .solver import _angles
from research.pc_matched.rt import MPC_CM


@lru_cache(maxsize=1)
def _kernel():
    src = Path(__file__).with_suffix('.cpp')
    with tempfile.TemporaryDirectory(prefix='pc_sparse_finite_') as td:
        binary = Path(td) / 'sparse.so'
        subprocess.run([os.environ.get('CXX', 'g++'), '-O3', '-std=c++17', '-shared',
                        '-fPIC', '-fopenmp', str(src), '-o', str(binary)], check=True)
        lib = ctypes.CDLL(str(binary))
    p = ctypes.c_void_p
    fun = lib.sparse_highz
    fun.argtypes = [ctypes.c_int] + [p]*4 + [ctypes.c_double]*2 + [p]*4
    fun.restype = ctypes.c_int
    digests = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
               for path in (src, src.with_name('packed_reference.cpp'), src.with_name('transport_kernel.cpp'))}
    return fun, digests


def solve(source, capacity, *, box_len, redshift, nH_mean_comoving_cm3=CAMPAIGN_NH, sigma_cm2=CAMPAIGN_SIGMA):
    """Return the neutral field and finite-photon audit with one CPU worker.

    An unvisited cell with an optical-depth margin above 80 can absorb its native
    supply directly. Upon receiving a nonlocal packet, the cell becomes explicit.
    A collision beyond that margin omits less than exp(-80) of the incoming dose
    in exact arithmetic. Comparisons to the stock implementation therefore use a
    field tolerance, including floating-point roundoff in the direct local sums.
    """
    if np.iscomplexobj(source) or np.iscomplexobj(capacity):
        raise ValueError('Physical input fields must be real')
    s, c = (np.ascontiguousarray(a, dtype=np.float64) for a in (source, capacity))
    if s.ndim != 3 or s.shape != c.shape or len(set(s.shape)) != 1:
        raise ValueError('Expected two aligned cubic coeval arrays')
    n = len(c)
    if n < 4 or n > 128 or n & (n-1):
        raise ValueError('Use a power-of-two grid side from 4 to 128')
    if not np.isfinite(s).all() or not np.isfinite(c).all() or np.any(s < 0.) or np.any(c <= 0.):
        raise ValueError('Expected nonnegative finite photon counts and positive finite atom counts')
    if (not np.isfinite((box_len, redshift, nH_mean_comoving_cm3, sigma_cm2)).all()
            or box_len <= 0. or redshift < 0. or nH_mean_comoving_cm3 < 0. or sigma_cm2 < 0.):
        raise ValueError('Invalid geometry or opacity')
    k = nH_mean_comoving_cm3*sigma_cm2*(1.+redshift)**2*(box_len/n*MPC_CM)
    if not np.isfinite(k):
        raise ValueError('Optical depth exceeds supported range')
    total = s.sum(dtype=np.longdouble)
    if max(total, c.sum(dtype=np.longdouble)) > np.finfo(float).max:
        raise ValueError('Native inventory exceeds supported range')

    directions, weights = _angles(96, None, None)
    ions = np.zeros_like(c)
    unresolved = np.zeros(1, dtype=np.longdouble)
    escaped = np.zeros(96, dtype=np.float64)
    stats = np.zeros(3, dtype=np.int64)
    kernel, hashes = _kernel()
    start = time.perf_counter()
    rc = kernel(n, *[a.ctypes.data for a in (s, weights, c, directions)], k, TOLERANCE,
                *[a.ctypes.data for a in (ions, unresolved, escaped, stats)])
    if rc:
        raise RuntimeError(f'Sparse finite transport failed with code {rc}')
    used, outflow = ions.sum(dtype=np.longdouble), escaped.sum(dtype=np.longdouble)
    residual = abs(total-used-outflow-unresolved[0])/(total or 1.)
    field = 1.-ions/c
    if not np.isfinite(field).all() or np.any(field < 0.) or np.any(field > 1.) or residual > 2.e-12:
        raise RuntimeError('Sparse finite transport failed the field or photon audit')
    audit = dict(complete=True, backend='sparse_finite_reference', box_len_cMpc=float(box_len),
                 redshift=float(redshift), grid_side=n, threads=1, exposure_steps=32,
                 directions=96, boundary='source_periodic_cube', transport_mode='characteristic',
                 sigma_cm2=float(sigma_cm2), nH_mean_comoving_cm3=float(nH_mean_comoving_cm3),
                 exhaustion_tolerance=TOLERANCE, elapsed_seconds=time.perf_counter()-start,
                 explicit_hosts_initial=int(stats[0]), explicit_hosts_final=int(stats[2]), sweeps=int(stats[1]),
                 emitted=float(total), absorbed=float(used), unresolved_photons=float(unresolved[0]),
                 escaped_photons=float(outflow), relative_photon_residual=float(residual),
                 kernel_sha256=hashes.copy())
    return field, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native', type=Path)
    parser.add_argument('paired', type=Path)
    parser.add_argument('--redshift', type=float, required=True)
    parser.add_argument('--box', type=float, required=True)
    args = parser.parse_args()
    if args.native.resolve() == args.paired.resolve():
        parser.error('Use separate native and paired archives')
    with np.load(args.native, allow_pickle=False) as data:
        fields = {key: data[key] for key in ('x', 's', 'c') if key in data}
    if not {'s', 'c'} <= set(fields):
        parser.error('The native archive must contain source s and capacity c')
    if 'x' in fields and fields['x'].shape != fields['c'].shape:
        parser.error('Native x and c grids must align')
    fields['t'], audit = solve(fields['s'], fields['c'], redshift=args.redshift, box_len=args.box)
    with args.native.open('rb') as f:
        audit['native_sha256'] = hashlib.file_digest(f, 'sha256').hexdigest()
    fields['audit'] = json.dumps(audit, allow_nan=False)
    args.paired.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.paired.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        with staged.open('wb') as stream:
            np.savez(stream, **fields)
        os.replace(staged, args.paired)
    finally:
        staged.unlink(missing_ok=True)
    print(fields['audit'])


if __name__ == '__main__':
    main()
