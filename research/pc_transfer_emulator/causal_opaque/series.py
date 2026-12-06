"""Evaluate a frozen photon-conserving surrogate against independent coeval references."""
import argparse
import hashlib
import fcntl
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from research.pc_analytic import packed_reference
from research.pc_transfer_emulator import evaluate, source_limited, transport
from research.pc_analytic_emulator.late_candidate import local_bound
from research.pc_analytic_emulator.late_validation import LEDGER_TOL
from research.pc_transfer_emulator.opacity_network import run as opacity
from research.pc_transfer_emulator.validated import run as validated
from . import run, sparse_backend


def predict_fields(model, method, s, c, z, *, box, threads, audit=None):
    if method == "opacity_relu_hybrid":
        from research.pc_transfer_emulator.opacity_network import hybrid
        p, reserve, transport_audit = hybrid.predict(model, s, c, z, box=box, threads=threads)
        if audit is not None:
            audit.update(transport_audit)
        return p, reserve
    if method == "opacity_relu_auto":
        from research.pc_transfer_emulator.opacity_network import sparse
        # Sparse lists stay small when few source cells exhaust their local capacity.
        if np.count_nonzero(s>c) <= .015*c.size:
            p, reserve, _ = sparse.predict(model,s,c,z,box=box)
            return p, reserve
    if method in ("opacity_relu","opacity_relu_auto"):
        p, reserve, _ = opacity.predict(model, s, c, z, box=box, threads=threads)
        return p, reserve
    if method == "opaque_sparse":
        direct = source_limited.predict(s, c, z, box_len=box)
        if direct is not None:
            return direct
        front, _, _ = sparse_backend.features(s, c)
        return transport.readout(model, front, s, c, z, local_bound(s,c,z,box), box_len=box)
    p, reserve, _, _ = run.predict(model, s, c, z, box=box, threads=threads, backend="packed")
    return p, reserve


def score_field(seed, z, box, x, s, c, t, p, reserve):
    if box != validated.BOX:
        return evaluate.score(x,s,c,t,p,reserve,z,box=box)
    m = validated.score(seed,z,x,s,c,t,p,reserve,direct=False)
    physical = m["physical_band"]
    failed = m["failed_checks"]
    return dict(m, strict_failures=failed, strict_pass=not failed, core_mask_pass="core@95" not in failed,
                both_power_pass=("physical_power" not in failed) if m["teacher_mass"] > 0. else None,
                signed_mass_error=m["predicted_mass"]-m["teacher_mass"],
                ledger_passed=m["relative_ledger"] <= 1.e-10,
                worst_low_k_fractional_error=physical["raw"],
                worst_normalized_low_k_fractional_error=physical["normalized"])


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def implementation_hash():
    research=Path(__file__).resolve().parents[2]
    directories=("pc_analytic","pc_analytic_emulator","pc_mass_diagnostic","pc_transfer_emulator","pc_matched")
    files=sorted(path for name in directories for path in (research/name).rglob("*")
                 if path.suffix in {".py",".cpp",".h"} and not path.name.startswith("test_"))
    identity=hashlib.sha256()
    for path in files:
        identity.update(str(path.relative_to(research)).encode()+b"\0")
        identity.update(bytes.fromhex(digest(path)))
    return identity.hexdigest()


def run_series(args, epochs, model, identity):
    pairs=[(args.seed,z) for z in epochs]
    identity_path=args.output/"configuration.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("This output belongs to a different configuration. Choose a separate output directory.")
    validated.write(identity_path,identity)
    rows=[]
    for _,z in pairs:
        native=args.native/f"z{z:g}.npz"
        reference=None if args.reference is None else args.reference/f"field_{args.seed}_{z:g}.npz"
        hashes={"native":digest(native), "reference":digest(reference) if reference else None}
        out=args.output/"rows"/f"z{z:g}.json"
        if out.is_file():
            row=json.loads(out.read_text())
            if (row.get("input_sha256") != hashes or row.get("configuration") != identity["model_sha256"]
                    or row.get("seed") != args.seed or row.get("z") != z or row.get("model") != args.method):
                raise ValueError(f"Incompatible saved validation row at {out}")
        else:
            with np.load(native, allow_pickle=False) as f:
                x,s,c=(f[k] for k in ("x","s","c"))
            model_audit = {}
            start = perf_counter()
            p,reserve=predict_fields(model,args.method,s,c,z,box=args.box,threads=args.threads,
                                     audit=model_audit)
            model_seconds = perf_counter() - start
            teacher_audit = None
            teacher_seconds = None
            if reference is None:
                start = perf_counter()
                t,teacher_audit=packed_reference.solve(s,c,box_len=args.box,redshift=z,threads=args.threads)
                teacher_seconds = perf_counter() - start
            else:
                with np.load(reference,allow_pickle=False) as f:
                    if any(not np.array_equal(a,f[k]) for a,k in ((x,"x"),(s,"s"),(c,"c"))):
                        raise ValueError(f"Reference input grids differ at z={z:g}")
                    t=f["t"]
            row=score_field(args.seed,z,args.box,x,s,c,t,p,reserve)
            row.update(seed=args.seed,model=args.method,input_sha256=hashes,configuration=identity["model_sha256"],
                       model_preprojection_signed_ledger=model_audit.get("signed_raw_ledger"),
                       model_transport_audit=model_audit or None,
                       teacher_relative_ledger=(teacher_audit["relative_photon_residual"] if teacher_audit else None),
                       teacher_transport_audit=teacher_audit,
                       model_forward_seconds=model_seconds,teacher_forward_seconds=teacher_seconds)
            for key in ("model_preprojection_signed_ledger", "teacher_relative_ledger"):
                residual = row[key]
                if residual is not None and abs(residual) > LEDGER_TOL:
                    row["strict_failures"].append(key)
                    row["strict_pass"] = False
                    row["ledger_passed"] = False
            validated.write(out,row)
        rows.append(row)
        print(f"seed={args.seed} z={z:g} pass={row['strict_pass']} FP={row['core_fp']} FN={row['core_fn']}",flush=True)
    validated.write(args.output/"summary.json",evaluate.summarize(rows,expected_pairs=pairs))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native", required=True, type=Path, help="Directory of z<redshift>.npz with x, s, c")
    cli.add_argument("--seed", required=True, type=int)
    cli.add_argument("--prepare-native", action="store_true", help="Prepare the native 128-cubed ionization grid with 384-cubed initial conditions")
    cli.add_argument("--box", required=True, type=float)
    cli.add_argument("--method", choices=("opaque_sparse","opaque_packed","opacity_relu","opacity_relu_auto","opacity_relu_hybrid"), default="opaque_packed")
    cli.add_argument("--threads", default=1, type=int)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--redshifts", type=float, nargs="+",
                     help="Default: all 48 redshifts in the frozen L256 protocol")
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--reference", type=Path,
                     help="Optional directory of field_<seed>_<z>.npz containing x,s,c,t")
    args = cli.parse_args()
    if args.threads < 1 or args.threads > 32:
        cli.error("Use between 1 and 32 worker threads")
    model_file = args.model or (opacity.HERE/"model.json" if args.method.startswith("opacity_relu")
                                else validated.HERE/"l64_model.json")
    model=json.loads(model_file.read_text())
    epochs=args.redshifts or validated.EPOCHS
    if len(epochs)!=len(set(epochs)):
        cli.error("Each coeval may be listed once")
    if args.prepare_native:
        from research.pc_transfer_emulator.native_replay.replay import replay
        replay(args.seed, 128, 384, args.box, epochs, args.native)
    identity=dict(seed=args.seed,box=args.box,method=args.method,epochs=list(epochs),
                  model_sha256=digest(model_file), reference=str(args.reference.resolve()) if args.reference else "packed",
                  native_directory=str(args.native.resolve()), implementation_sha256=implementation_hash())
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"validation.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_series(args,epochs,model,identity)


if __name__ == "__main__":
    main()
