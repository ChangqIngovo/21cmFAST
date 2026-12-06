"""Join measured learned fields to independent finite spectra, counts, or full finite grids as available."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from research.pc_transfer_emulator.budget_match import spectra
from research.pc_transfer_emulator.photon_accounting.campaign import primary_power
from research.pc_transfer_emulator.photon_accounting.finite_controls import recount, score
from research.pc_transfer_emulator.photon_accounting.finite_learned import solve_frozen
from research.pc_transfer_emulator.validated.run import write


CANONICAL = "1 - absorbed / capacity"
REMAINING = "(capacity - absorbed) / capacity"


def store_array(path, field):
    with NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        tmp = Path(stream.name)
        try:
            np.save(stream,field,allow_pickle=False)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp,path)


def generate(fields, learned, model, model_sha, threads, alternative=None, seeds=None):
    """Capture both reported fractions from the identical C++ ion inventory in a single pass."""
    if alternative is not None and alternative.resolve() == learned.resolve():
        raise ValueError("The two readout conventions need distinct output directories")
    for source in sorted(fields.glob("seed*/z*/*/fields.npz")):
        ident = json.loads(source.with_name("identity.json").read_text())
        if seeds is not None and ident["seed"] not in seeds:
            continue
        rel = source.parent.relative_to(fields)
        base = learned / rel
        base.mkdir(exist_ok=True,parents=True)
        with (base/"prediction.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            with source.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            receipt = base / "audit.json"
            with np.load(source, allow_pickle=False) as f:
                s,c = f["s"],f["c"]
            if receipt.exists():
                audit = json.loads(receipt.read_text())
                if (audit.get("source_archive_sha256") != digest or audit["model_sha256"] != model_sha
                        or audit["readout_convention"] != CANONICAL):
                    raise ValueError(f"Different existing learned run: {base}")
                if alternative is None:
                    continue
                ions = np.load(base/"ions.npy",allow_pickle=False)
                if hashlib.sha256(np.ascontiguousarray(ions)).hexdigest() != audit["ions_sha256"]:
                    raise ValueError(f"Transported inventory checksum mismatch: {base}")
            else:
                capture = {}
                field, audit = solve_frozen(s,c,redshift=ident["z"],box_len=ident["L"],threads=threads,
                                            model_path=model,expected_sha256=model_sha,inventory=capture)
                ions = capture["absorbed"]
                if not np.array_equal(field, 1. - ions/c):
                    raise ValueError("Delivered canonical field differs from its actual ion inventory")
                audit.update(source_archive_sha256=digest,readout_convention=CANONICAL,
                             field_origin="actual_forward_run",ions_sha256=hashlib.sha256(np.ascontiguousarray(ions)).hexdigest(),
                             xhi_sha256=hashlib.sha256(np.ascontiguousarray(field)).hexdigest())
                store_array(base/"ions.npy",ions)
                store_array(base/"y.npy",field)
                write(receipt,audit)
                print(f"Saved canonical and ion inventory: {rel}",flush=True)
            if alternative is not None:
                alt = alternative / rel
                alt.mkdir(parents=True,exist_ok=True)
                remaining=(c-ions)/c
                alt_hash=hashlib.sha256(np.ascontiguousarray(remaining)).hexdigest()
                if (alt/"audit.json").exists():
                    old=np.load(alt/"y.npy",allow_pickle=False)
                    if not np.array_equal(old,remaining):
                        raise ValueError(f"Alternate arithmetic no longer agrees with stored field: {alt}")
                else:
                    store_array(alt/"y.npy",remaining)
                write(alt/"audit.json",dict(recount(remaining,s,c,audit),readout_convention=REMAINING,
                      field_origin="same_forward_run_alternate_readout",xhi_sha256=alt_hash,
                ))


def progress(fields, learned, truth_dir, *, model_sha, legacy_readout=None, recast=False):
    rows = []
    for path in sorted(learned.glob("seed*/z*/*/audit.json")):
        rel = path.parent.relative_to(learned)
        source = fields / rel / "fields.npz"
        identity = json.loads((source.parent / "identity.json").read_text())
        with source.open("rb") as stream:
            input_sha = hashlib.file_digest(stream,"sha256").hexdigest()
        audit = json.loads(path.read_text())
        if audit["model_sha256"] != model_sha:
            raise ValueError(f"Wrong checkpoint for {rel}")
        pred = np.load(path.with_name("y.npy"),allow_pickle=False)
        output_sha = hashlib.sha256(np.ascontiguousarray(pred)).hexdigest()
        if (audit.get("source_archive_sha256",input_sha) != input_sha
                or audit.get("xhi_sha256",output_sha) != output_sha):
            raise ValueError(f"Learned source or field checksum mismatch for {rel}")
        with np.load(source,allow_pickle=False) as f:
            s,c = f["s"],f["c"]
        if (pred.shape != c.shape or not np.isfinite(pred).all() or np.any((pred<0)|(pred>1)) or
                not np.isclose(np.sum(s,dtype=np.longdouble),audit["emitted"],rtol=1e-14,atol=0.) or
                not np.isclose(np.sum(c*pred,dtype=np.longdouble),audit["neutral_atoms"],rtol=1e-14,atol=0.)):
            raise ValueError(f"Learned field differs from its delivered-photon audit: {rel}")
        z, seed, arm, alpha, box = (identity[k] for k in ("z","seed","arm","alpha_esc","L"))
        expected_dir = Path(f"seed{seed}") / f"z{z:g}" / (arm + ("_falling" if alpha < 0 else "_rising"))
        if rel != expected_dir:
            raise ValueError(f"Mislabeled source archive: {source}")
        formula = audit.get("readout_convention", legacy_readout)
        if formula not in (REMAINING,CANONICAL):
            raise ValueError(f"Explicit readout provenance required for prior cache {rel}")
        origin = audit.get("field_origin","declared_legacy_forward_run")
        source_fraction_sha = None
        if recast:
            if formula != REMAINING:
                raise ValueError("Only an archived (c-ions)/c field can be recast")
            # The archived fraction is already rounded. This is a sensitivity
            # diagnostic. The recovered ions are not an independently stored inventory.
            source_fraction_sha = output_sha
            pred = 1. - (c - pred*c)/c
            output_sha = hashlib.sha256(np.ascontiguousarray(pred)).hexdigest()
            origin = "algebraic_recast_from_saved_remaining_fraction"
            audit = dict(recount(pred,s,c,audit),xhi_sha256=output_sha,
                         readout_convention=CANONICAL,field_origin=origin)
            formula = CANONICAL
        row = dict(seed=seed,z=z,arm=arm,alpha_esc=alpha,grid=identity["N"],
                   readout_convention=formula,field_origin=origin,
                   source_fraction_sha256_if_recast=source_fraction_sha,
                   fields_sha256=input_sha,learned_xhi_sha256=output_sha,
                   learned_xHI_volume=float(pred.mean()),learned_xHI_mass=float(np.average(pred,weights=c)),
                   learned_core=int(np.count_nonzero(pred>.9)),learned_audit=audit,
                   evidence="learned_field_only")
        receipt_name = Path(f"seed{seed}") / f"z{z:g}" / f"{arm}-{alpha:g}.json"
        receipt = truth_dir / "teacher_export_metrics" / receipt_name
        if not receipt.exists():
            receipt = truth_dir / receipt_name
        if receipt.is_file() and not receipt.is_symlink():
            ref = json.loads(receipt.read_text())
            if ref["npz_sha256"] != input_sha:
                raise ValueError(f"Reference source mismatch for {rel}")
            t = ref["methods"]["finite_PC"]
            f = t["spectra"]
            measured = spectra.spectra(pred,c,box)
            p = primary_power(measured["delta2_B"],f["delta2_B"],np.array(f["primary_shell"],bool),
                              float(np.mean(c*pred)),t["mean_B"])
            teacher_audit = ref["finite_audit"]
            row.update(evidence="field_means_core_counts_and_spectra",teacher_xHI_volume=t["xHI_volume"],
                       teacher_xHI_mass=t["xHI_mass"],teacher_core=t["core_teacher"],
                       teacher_absorbed=teacher_audit["absorbed"],teacher_escaped=teacher_audit["escaped_photons"],
                       teacher_unprocessed=teacher_audit["unresolved_photons"],
                       teacher_ledger=teacher_audit["relative_photon_residual"],
                       primary_shells=p["primary_shells"],
                       raw_power_fraction=p["max_primary_fractional_power_error"],
                       normalized_power_fraction=p["max_primary_normalized_fractional_power_error"],
                       both_primary_power_pass_5pct=p["both_primary_power_pass_5pct"])
            saved_t = truth_dir / "teacher" / rel / "finite_xHI.npy"
            teacher_sha = ref.get("finite_xHI_raw_sha256")
            if saved_t.exists() and teacher_sha is not None:
                field = np.load(saved_t,allow_pickle=False)
                if hashlib.sha256(np.ascontiguousarray(field)).hexdigest() != teacher_sha:
                    raise ValueError(f"Teacher grid checksum mismatch for {rel}")
                m = score(dict(s=s,c=c),field,pred,box=box)
                row.update(evidence="paired_fields",teacher_xhi_sha256=teacher_sha,
                           field_MAE=m["MAE_vs_finite"],core_fp=m["core_fp"],core_fn=m["core_fn"],
                           phase_disagreement=m["phase_disagreement_vs_finite"])
        rows.append(row)
    contrasts = []
    pairs = {}
    for r in rows:
        pairs.setdefault((r["seed"], r["z"], r["arm"]), {})[r["alpha_esc"]] = r
    for (seed, z, arm), group in sorted(pairs.items()):
        if set(group) != {-.5, .5}:
            continue
        falling, rising = group[-.5], group[.5]
        contrasts.append(dict(seed=seed,z=z,arm=arm,**{
            label: rising[label]-falling[label] for label in (
                "learned_xHI_mass","learned_xHI_volume","teacher_xHI_mass","teacher_xHI_volume")
            if label in rising and label in falling}))
    return dict(checkpoint=model_sha,units="effective mean-cell photon counts; fractional powers",
                directional_difference="rising minus falling",slope_pairs=contrasts,measured_cubes=len(rows),
                algebraic_recasts=sum(r["field_origin"]=="algebraic_recast_from_saved_remaining_fraction" for r in rows),
                paired_fields=sum(r["evidence"] == "paired_fields" for r in rows),measurements=rows)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for n in ("fields","learned","truth-dir","output"):
        cli.add_argument("--"+n,required=True,type=Path)
    cli.add_argument("--model-sha",required=True)
    cli.add_argument("--model",type=Path,help="Generate the learned fields before joining them to references")
    cli.add_argument("--threads",type=int,default=1)
    cli.add_argument("--seeds",type=int,nargs="+")
    cli.add_argument("--alternative",type=Path,help="Capture (c-ions)/c from the same measured ions")
    cli.add_argument("--legacy-readout",choices=(CANONICAL,REMAINING),help="Explicit provenance for unlabeled older caches")
    cli.add_argument("--recast",action="store_true",help="Recompute the canonical observable using ions reconstructed from an archived remaining-fraction grid, without claiming a new forward solve")
    args=cli.parse_args()
    if args.model is not None:
        generate(args.fields,args.learned,args.model,args.model_sha,args.threads,args.alternative,args.seeds)
    write(args.output,progress(args.fields,args.learned,args.truth_dir,model_sha=args.model_sha,
                               legacy_readout=args.legacy_readout,recast=args.recast))
