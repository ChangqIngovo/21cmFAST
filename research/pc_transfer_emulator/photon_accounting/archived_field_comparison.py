"""Compare native ES and finite transport with a hash-identified archived teacher cube."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.gadi_campaign.protocol import MODEL_PATH, MODEL_SHA256
from research.pc_transfer_emulator.validated.run import write
from tools.validate_lagrangian_slope import Native, ROOT, SRC, TEMPLATE, sha

from . import native_control
from .finite_controls import score
from .finite_learned import solve_frozen


def measure(archive, method, library, threads):
    with np.load(archive, allow_pickle=False) as bundle:
        meta = json.loads(bundle["metadata_json"].item())
        names = ("source", "capacity", "native_ES_xHI", "teacher_xHI")
        fields = {key: bundle[key] for key in names}
    grid, z, box = meta["grid_cells_per_axis"], meta["z"], meta["box_cMpc"]
    hashes = {k: hashlib.sha256(np.ascontiguousarray(v)).hexdigest() for k, v in fields.items()}
    for key, field in fields.items():
        if (hashes[key] != meta["array_sha256"][key] or field.shape != (grid,) * 3
                or not np.isfinite(field).all()):
            raise ValueError(f"Invalid archived {key}")
    s, c, stock, t = (fields[key] for key in names)
    if (box != 256 or not np.isfinite(z) or np.any(s < 0) or np.any(c <= 0)
            or np.any((stock < 0) | (stock > 1)) or np.any((t < 0) | (t > 1))):
        raise ValueError("Invalid L256 archive or unphysical field")
    inputs = {"s": s, "c": c}
    result = dict(archive_sha256=sha(archive), array_sha256=hashes, source_archive=archive.name,
                  grid=grid, seed=meta["seed"], z=z, box_cMpc=box,
                  emitted_per_capacity=float(s.sum(dtype=float)/c.sum(dtype=float)),
                  finite_teacher_volume=float(t.mean(dtype=float)),
                  finite_teacher_mass=float(np.average(t, weights=c)),
                  teacher_core_cells=int(np.count_nonzero(t > 0.9)),
                  teacher_origin=meta["teacher"], measurements={})
    if method in ("closed", "all"):
        native = Native(library, grid, SRC, TEMPLATE, ROOT/"src/py21cmfast/_data")
        result["native_library_sha256"] = sha(library)
        with native_control.archived_state(native, s, c, z) as args:
            _, reproduced = native.ionize(*args, z, 0)
            delta = float(np.max(np.abs(reproduced.astype(float) - stock)))
            if delta > native_control.STOCK_FIELD_ATOL:
                raise ValueError(f"Replayed stock ES differs from the archive by {delta}")
            result["max_abs_replayed_stock_delta"] = delta
            native.params[0].N_THREADS = threads
            for code, name in ((4, "global_budget_ES"), (5, "continuous_budget_ES")):
                rec, x = native.ionize(*args, z, code)
                audit = native_control.audit_field(s, c, x, native_control._native_audit(rec))
                result["measurements"][name] = dict(audit=audit, **score(inputs, t, x, box=box))
    if method in ("finite", "all"):
        y, audit = solve_frozen(s, c, redshift=z, box_len=box, threads=threads,
                                model_path=ROOT/MODEL_PATH, expected_sha256=MODEL_SHA256)
        result["measurements"]["finite_learned"] = dict(audit=audit, **score(inputs, t, y, box=box))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--method", choices=("closed", "finite", "all"), default="all")
    parser.add_argument("--library", type=Path, help="Native C library for the closed ES modes")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 33), default=1, metavar="1..32")
    args = parser.parse_args()
    if args.method != "finite" and not args.library:
        parser.error("Closed ES comparisons need --library")
    if args.output.resolve() in {p.resolve() for p in (args.archive, args.library) if p}:
        parser.error("Choose a separate output file")
    write(args.output, measure(args.archive, args.method, args.library, args.threads))
