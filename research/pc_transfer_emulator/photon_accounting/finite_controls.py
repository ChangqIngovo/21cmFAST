"""Score slope-paired native source archives against a finite transport teacher."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from research.pc_analytic import packed_reference
from research.pc_transfer_emulator.budget_match import spectra
from research.pc_transfer_emulator.fesc_validation.protocol import MODEL_SHA256
from research.pc_transfer_emulator.photon_accounting.campaign import primary_power, statistics
from research.pc_transfer_emulator.photon_accounting.finite_learned import solve_frozen
from research.pc_transfer_emulator.validated.run import write


def score(fields, teacher, prediction, *, box):
    s,c = fields["s"], fields["c"]
    row = statistics(prediction,c,s,teacher)
    t, p = (spectra.spectra(x,c,box) for x in (teacher,prediction))
    primary = np.asarray(t["primary_shell"], dtype=bool)
    row.update(primary_power(p["delta2_B"],t["delta2_B"],primary,row["mean_B"],float(np.mean(c*teacher))))
    return row


def recount(field, source, capacity, audit):
    """Recount a particular published floating-point fraction, retaining the native transport counters."""
    c = np.asarray(capacity, dtype=np.longdouble)
    photons = np.sum(source, dtype=np.longdouble)
    absorbed = np.sum(c*(1 - np.asarray(field, dtype=np.longdouble)))
    residual = abs(photons - absorbed - audit["escaped"] - audit["unprocessed"]) / (photons or 1.)
    return dict(audit,absorbed=float(absorbed),neutral_atoms=float(np.sum(c*field)),relative_ledger=float(residual))


def compare(fields, model, output, threads, model_sha, grid, truth_dir=None, readout="canonical"):
    formula = {"canonical":"1 - absorbed / capacity","remaining":"(capacity - absorbed) / capacity"}[readout]
    for folder in sorted((fields / f"N{grid}").glob("seed*/z*/*")):
        ident = json.loads((folder / "identity.json").read_bytes())
        alpha = ident["alpha_esc"]
        if ident["N"] != grid or alpha not in (-.5, .5):
            raise ValueError(f"Unexpected grid geometry or slope at {folder}")
        slope = "falling" if alpha < 0 else "rising"
        expected = Path(f"seed{ident['seed']}") / f"z{ident['z']:g}" / f"{ident['arm']}_{slope}"
        if folder.relative_to(fields / f"N{grid}") != expected:
            raise ValueError(f"Native archive path and realization metadata disagree at {folder}")
        path = folder / "fields.npz"
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream,"sha256").hexdigest()
        rel = folder.relative_to(fields)
        dest = output / rel / "finite.json"
        if dest.exists():
            old = json.loads(dest.read_bytes())
            if (old["fields_sha256"] != sha or old["model_sha256"] != model_sha
                    or old.get("readout_convention") != formula):
                raise ValueError(f"Existing score belongs to different inputs: {dest}")
            continue
        with np.load(path,allow_pickle=False) as f:
            data = {k:f[k] for k in ("s","c","x")}
        if any(x.shape != (grid,)*3 for x in data.values()):
            raise ValueError(f"Unexpected native grid shape at {path}")
        z, box = float(ident["z"]), float(ident["L"])
        if truth_dir is None:
            t, ta = packed_reference.solve(data["s"],data["c"],box_len=box,redshift=z,threads=threads)
        else:
            zname = f"z{z:g}"
            seedname = f"seed{ident['seed']}"
            saved = truth_dir / "teacher" / seedname / zname / folder.name / "finite_xHI.npy"
            t = np.load(saved,allow_pickle=False)
            receipt_name = Path(seedname) / zname / f"{ident['arm']}-{ident['alpha_esc']:g}.json"
            receipt_path = truth_dir / "teacher_export_metrics" / receipt_name
            if not receipt_path.exists():
                receipt_path = truth_dir / receipt_name
            receipt = json.loads(receipt_path.read_text())
            if receipt["npz_sha256"] != sha or receipt["finite_xHI_raw_sha256"] != hashlib.sha256(np.ascontiguousarray(t)).hexdigest():
                raise ValueError(f"Finite reference differs from its coeval receipt: {saved}")
            ta = receipt["finite_audit"]
        inventory = {} if readout == "remaining" else None
        y, audit = solve_frozen(data["s"],data["c"],model_path=model,expected_sha256=model_sha,
                                box_len=box,redshift=z,threads=threads,inventory=inventory)
        if inventory is not None:
            y = (data["c"]-inventory["absorbed"])/data["c"]
            audit = recount(y,data["s"],data["c"],audit)
        row = dict(grid=grid,seed=ident["seed"],z=z,box_len=box,arm=ident["arm"],
                   alpha_esc=ident["alpha_esc"],fields_sha256=sha,model_sha256=model_sha,
                   readout_convention=formula,
                   teacher_xHI_volume=float(np.mean(t)),teacher_xHI_mass=float(np.average(t,weights=data["c"])),
                   xhi_sha256=hashlib.sha256(np.ascontiguousarray(y)).hexdigest(),
                   teacher_xhi_sha256=hashlib.sha256(np.ascontiguousarray(t)).hexdigest(),
                   teacher_audit=ta, learned_audit=audit, **score(data,t,y,box=box))
        write(dest,row)
        print(f"{rel}: MAE={row['MAE_vs_finite']:.3g}, FP/FN={row['core_fp']}/{row['core_fn']}",flush=True)


def summarize(output, grid):
    rows = [json.loads(p.read_text()) for p in sorted((output / f"N{grid}").glob("seed*/z*/*/finite.json"))]
    by_pair = {}
    for r in rows:
        k = (r["seed"], r["z"], r["arm"])
        pair = by_pair.setdefault(k, {})
        if r["alpha_esc"] in pair:
            raise ValueError(f"Duplicate slope in {k}")
        pair[r["alpha_esc"]] = r
    contrasts = []
    for (seed,z,arm), by_slope in sorted(by_pair.items()):
        fall, rise = by_slope[-.5], by_slope[.5]
        contrasts.append(dict(seed=seed,z=z,arm=arm,**{k: rise[k]-fall[k] for k in (
            "teacher_xHI_mass","teacher_xHI_volume","xHI_mass","xHI_volume")}))
    models = {r["model_sha256"] for r in rows}
    formulas = {r["readout_convention"] for r in rows}
    if len(models) != 1 or len(formulas) != 1:
        raise ValueError("Incomplete or mixed checkpoint/readout identities")
    return dict(grid=grid,cubes=len(rows),checkpoint=models.pop(),readout_convention=formulas.pop(),
                field_origin="actual_forward_run",core_fp=sum(r["core_fp"] for r in rows),
                core_fn=sum(r["core_fn"] for r in rows),max_MAE=max(r["MAE_vs_finite"] for r in rows),
                max_ledger=max(r["learned_audit"]["relative_ledger"] for r in rows),
                both_power_pass=sum(r["both_primary_power_pass_5pct"] is True for r in rows),
                max_raw_power_fraction=max(r["max_primary_fractional_power_error"] for r in rows),
                max_normalized_power_fraction=max(r["max_primary_normalized_fractional_power_error"] for r in rows),
                rising_minus_falling=contrasts,
                fields=[{k:r[k] for k in ("seed","z","arm","alpha_esc","fields_sha256","MAE_vs_finite",
                        "core_fp","core_fn","primary_defined","both_primary_power_pass_5pct")} for r in rows])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("fields","model","output"):
        cli.add_argument(f"--{name}",type=Path,required=True)
    cli.add_argument("--model-sha",default=MODEL_SHA256)
    cli.add_argument("--threads",default=1,type=int)
    cli.add_argument("--grid",choices=(32,128),type=int,required=True)
    cli.add_argument("--readout",choices=("canonical","remaining"),default="canonical")
    cli.add_argument("--truth-dir",type=Path)
    args = cli.parse_args()
    compare(**vars(args))
    write(args.output / f"N{args.grid}_summary.json",summarize(args.output,args.grid))
