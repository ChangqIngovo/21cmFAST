"""Summarize complete matrices of independently regenerated 21cmFAST coevals."""
import argparse
import csv
import gzip
import io
import hashlib
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

SEEDS = (107031, 107097, 107137)
EPOCHS = tuple(sorted({i/2 for i in range(6,41)} | {i/10 for i in range(60,71)}
                      | {6.15, 6.25, 6.275, 6.325, 6.35}, reverse=True))
ARMS = ("original", "matched")
METHODS = ("stock_ES", "finite_PC", "global_budget_ES", "periodic")
MASS_TOL, ORDER_TOL, POWER_TOL = 1e-5, .01, .05


def primary_power(candidate, truth):
    s, t = candidate["spectra"], truth["spectra"]
    for key in ("k_cMpc_inv", "modes", "primary_shell", "edges_cMpc_inv", "k_nyquist"):
        if s[key] != t[key]:
            raise ValueError(f"Shells differ in {key}")
    powers = list(zip(s["primary_shell"], s["delta2_B"], t["delta2_B"], strict=True))
    if any(min(a, b) < 0 or not math.isfinite(a+b) for _, a, b in powers):
        raise ValueError("Invalid power")
    primary = [(a, b) for selected, a, b in powers if selected]
    ratios = [a/b for a, b in primary if b > 0]
    if not primary:
        raise ValueError("Empty primary k band")
    complete = len(ratios) == len(primary)
    raw = max((abs(q-1.) for q in ratios), default=None)
    mt, mc = truth["xHI_mass"], candidate["xHI_mass"]
    # At equal density field, <B_true>/<B_candidate> equals their mass-fraction ratio.
    norm = max((abs(q * (mt/mc)**2 - 1.) for q in ratios), default=None) if mc > 0 and mt > 0 else None
    return dict(teacher_signal=mt>0, raw_power_error=raw, normalized_power_error=norm,
                primary_shells=len(primary), defined_shells=len(ratios),
                raw_pass=bool(complete and raw is not None and raw <= POWER_TOL),
                normalized_pass=bool(complete and norm is not None and norm <= POWER_TOL))


def read_matrix(root, grid, epochs, seeds):
    cases, histories = [], []
    signature = hashlib.sha256()
    kernels = set()
    expected = set()
    for seed, z, arm in product(seeds, epochs, ARMS):
        slope_results = []
        for alpha in (-.5, .5):
            relative = f"seed{seed}/z{z:g}/{arm}-{alpha:g}.json"
            expected.add(relative)
            data = (root / relative).read_bytes()
            rec = json.loads(data)
            signature.update(relative.encode() + b"\0" + hashlib.sha256(data).digest())
            if (rec["seed"], rec["z"], rec["arm"], rec["alpha"]) != (seed, z, arm, alpha):
                raise ValueError(f"Inconsistent score identity in {relative}")
            finite, native = rec["finite_audit"], rec["native_audit"]
            if not (finite["complete"] and finite["grid_side"]==grid and finite["redshift"]==z
                    and finite["box_len_cMpc"]==256 and finite["directions"]==96
                    and finite["exposure_steps"]==32 and finite["relative_photon_residual"]<=1e-10):
                raise ValueError(f"Incomplete or inconsistent finite transport in {relative}")
            kernels.add(tuple(sorted(finite["kernel_sha256"].items())))
            m = rec["methods"]
            if set(m)!=set(METHODS):
                raise ValueError(f"Incomplete candidate matrix in {relative}")
            if not math.isclose(native["pc_photons"],finite["emitted"],rel_tol=1e-12):
                raise ValueError(f"Native and finite solvers received different source budgets in {relative}")
            native_rel = abs(native["pc_photons"]-native["pc_ionized_atoms"]-native["pc_remaining_photons"]) / (native["pc_photons"] or 1.)
            if native_rel>1e-10:
                raise ValueError(f"Native ledger failed in {relative}")
            slope_results.append(m)
            for name in METHODS:
                r, truth = m[name], m["finite_PC"]
                if r["core_tp"]+r["core_fp"] != r["core_predicted"] or r["core_tp"]+r["core_fn"] != r["core_teacher"]:
                    raise ValueError(f"Inconsistent core counts in {relative}")
                powers = primary_power(r, truth)
                endpoint = not (r["missed_saturation"] or r["false_saturation"])
                power_good = powers["raw_pass"] and powers["normalized_pass"]
                fit = endpoint and r["core_precision_recall_pass"] and (not powers["teacher_signal"] or power_good)
                cases.append(dict(grid=grid, seed=seed, z=z, arm=arm, alpha=alpha, method=name,
                                  **{k:v for k,v in r.items() if k!="spectra"}, **powers,
                                  native_relative_ledger=native_rel,
                                  finite_relative_ledger=finite["relative_photon_residual"],
                                  endpoint_pass=endpoint, finite_joint_pass=fit,
                                  closed_and_finite_pass=fit and r["closed_mass_within_tolerance"]))
        for name in METHODS:
            lo, hi = slope_results
            dv = hi[name]["xHI_volume"]-lo[name]["xHI_volume"]
            dm = hi[name]["xHI_mass"]-lo[name]["xHI_mass"]
            ref = hi["finite_PC"]["xHI_volume"]-lo["finite_PC"]["xHI_volume"]
            histories.append(dict(grid=grid,seed=seed,z=z,arm=arm,method=name,delta_volume=dv,
                                  delta_mass=dm,finite_delta_volume=ref,
                                  opposite_strict_sign=dv*ref<0, both_resolved=min(abs(dv),abs(ref))>=ORDER_TOL))
    if len(kernels)!=1:
        raise ValueError("Inconsistent finite solver versions")
    # Reading a specified fine cohort is allowed even when a disjoint seed is running.
    observed = {p.relative_to(root).as_posix() for seed in seeds for p in (root/f"seed{seed}").glob("z*/*.json")}
    if observed != expected:
        raise ValueError(f"Extra or missing scored snapshots: {sorted(expected ^ observed)[:5]}")
    return cases, histories, signature.hexdigest()


def summarize(rows):
    sig = [r for r in rows if r["teacher_signal"]]
    active = [r for r in rows if r["core_teacher"]]
    def total(group,k):
        return sum(r[k] for r in group)
    return dict(coevals=len(rows), mean_MAE=fmean(r["MAE_vs_finite"] for r in rows),
                max_MAE=max(r["MAE_vs_finite"] for r in rows),
                max_abs_mass_error_vs_closed=max(abs(r["signed_mass_error_vs_closed"]) for r in rows),
                closed_budget_pass=total(rows,"closed_mass_within_tolerance"),
                max_native_relative_ledger=max(r["native_relative_ledger"] for r in rows),
                max_finite_relative_ledger=max(r["finite_relative_ledger"] for r in rows),
                core_fp=total(rows,"core_fp"),core_fn=total(rows,"core_fn"),core_epochs=len(active),
                nonempty_core_pass=total(active,"core_precision_recall_pass"),
                empty_core_with_false_cells=sum(not r["core_teacher"] and r["core_predicted"]>0 for r in rows),
                signal_epochs=len(sig),saturated_teacher_epochs=len(rows)-len(sig),
                raw_pass=total(sig,"raw_pass"),normalized_pass=total(sig,"normalized_pass"),
                both_power_pass=sum(r["raw_pass"] and r["normalized_pass"] for r in sig),
                max_defined_raw_error=max((r["raw_power_error"] for r in sig if r["raw_power_error"] is not None),default=None),
                max_defined_normalized_error=max((r["normalized_power_error"] for r in sig if r["normalized_power_error"] is not None),default=None),
                false_saturations=total(rows,"false_saturation"),missed_saturations=total(rows,"missed_saturation"),
                finite_core_endpoint_power_pass=total(rows,"finite_joint_pass"),
                closed_and_finite_core_endpoint_power_pass=total(rows,"closed_and_finite_pass"))


def reference_replay(records, audit_path):
    """Compare independently generated native/finite scalar fields with archived Gadi values."""
    with audit_path.open(newline="") as stream:
        archived = {(int(r["seed"]), float(r["z"]), r["case"]): r for r in csv.DictReader(stream)}
    result = {}
    for method, prefix in (("stock_ES", "es"), ("finite_PC", "pc")):
        rows = [r for r in records if r["method"] == method]
        errors = {"volume": [], "mass": []}
        for r in rows:
            slope = "falling" if r["alpha"] < 0 else "rising"
            source = archived[r["seed"], r["z"], f"{r['arm']}_{slope}"]
            for weight in errors:
                column = f"xHI_{weight}"
                errors[weight].append(abs(r[column] - float(source[f"{prefix}_{column}"])))
        result[method] = {"coevals": len(rows), **{f"max_abs_{k}_difference": max(v) for k,v in errors.items()}}
    return result


def archived_incompatibilities(path):
    """Closed min(emitted,H) implies zero neutral fraction once emitted reaches H."""
    with path.open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    expected=set(product(SEEDS,EPOCHS,("original_flat","original_falling","original_rising","matched_falling","matched_rising")))
    if {(int(r["seed"]),float(r["z"]),r["case"]) for r in rows}!=expected or len(rows)!=len(expected):
        raise ValueError("Expected the complete 720-case reference audit")
    def process(group):
        src=[float(r["total_source_photons"])/float(r["total_capacity"]) for r in group]
        mass=[float(r["pc_xHI_mass"]) for r in group]
        return dict(coevals=len(group), closed_saturated=sum(e>=1 for e in src),
                    closed_saturated_finite_nonzero=sum(e>=1 and m>0 for e,m in zip(src,mass)),
                    closed_saturated_finite_above_tolerance=sum(e>=1 and m>MASS_TOL for e,m in zip(src,mass)),
                    incompatible_mass_above_tolerance=sum(abs(max(1-e,0.)-m)>MASS_TOL for e,m in zip(src,mass)))
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),all_cases=process(rows),
                by_case={k:process([r for r in rows if r["case"]==k]) for k in sorted({r["case"] for r in rows})})


def save_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(coarse, fine, output, archive, fine_seeds):
    resolutions=[(32,coarse,EPOCHS,SEEDS)]
    if fine:
        resolutions.append((128,fine,(7.5,),fine_seeds))
    cases, metrics, paired, summaries = [], [], [], {}
    for grid,root,epochs,seeds in resolutions:
        records, histories, digest=read_matrix(root,grid,epochs,seeds)
        cases.extend(records)
        groups=defaultdict(list)
        for r in records:
            groups[r["z"],r["arm"],r["method"]].append(r)
        for (z,a,m),rs in groups.items():
            metrics.append(dict(grid=grid,z=z,arm=a,method=m,**summarize(rs)))
        paired.extend(histories)
        stats={}
        for m in METHODS:
            rows=[r for r in histories if r["method"]==m]
            resolved=[r for r in rows if r["both_resolved"]]
            stats[m]=dict(**summarize([r for r in records if r["method"]==m]),
                          separate_arms={a:summarize([r for r in records if (r["method"],r["arm"])==(m,a)]) for a in ARMS},
                          paired_volume_effects=len(rows), resolved_effects=len(resolved),
                          opposite_when_both_resolved=sum(r["opposite_strict_sign"] for r in resolved))
        summaries[str(grid)]=dict(seeds=list(seeds),redshifts=list(epochs),inputs_sha256=digest,
                                  coevals_per_method=len(records)//len(METHODS),methods=stats)
        if grid == 128:
            summaries[str(grid)]["independent_replay_against_Gadi"] = reference_replay(records, archive)
    output.mkdir(parents=True,exist_ok=True)
    byz=defaultdict(list)
    for r in paired:
        byz[r["grid"],r["z"],r["arm"],r["method"]].append(r)
    responses=[dict(grid=g,z=z,arm=a,method=m,seeds=len(group),
                    mean_delta_volume=fmean(r["delta_volume"] for r in group),
                    mean_delta_mass=fmean(r["delta_mass"] for r in group),
                    negative_volume_seeds=sum(r["delta_volume"]<0 for r in group),
                    positive_volume_seeds=sum(r["delta_volume"]>0 for r in group),
                    opposite_resolved=sum(r["both_resolved"] and r["opposite_strict_sign"] for r in group))
               for (g,z,a,m),group in byz.items()]
    result=dict(geometry="256 cMpc, initial DIM = 3 times ionization grid", resolutions=summaries,
                metrics=dict(closed_mass_abs_tolerance=MASS_TOL,minimum_resolved_volume_effect=ORDER_TOL,
                             minimum_core_precision_and_recall=.95,raw_and_normalized_power_max_relative_error=POWER_TOL,
                             comparison="Paired coeval against finite source-periodic-cube reference. All whole shells with upper edge <= kNy/2 must be defined for a nonzero reference. Normalized power divides each spectrum by its own squared mean B. Saturated references use exact endpoint and core checks. Closed mass checks are reported separately."),
                z7_5_mean_rising_minus_falling=[r for r in responses if r["z"]==7.5],
                archived_N128_incompatibilities=archived_incompatibilities(archive))
    with TemporaryDirectory(dir=output) as temp:
        stage=Path(temp)
        with (stage / "per_coeval.csv.gz").open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
                with io.TextIOWrapper(zipped, encoding="utf8", newline="") as stream:
                    writer=csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in cases for k in r)))
                    writer.writeheader()
                    writer.writerows(cases)
        save_csv(stage/"by_redshift.csv",metrics)
        save_csv(stage/"slope_response.csv",responses)
        save_csv(stage/"z7_5_by_seed.csv",[r for r in paired if r["z"]==7.5])
        (stage/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        for path in [stage / "per_coeval.csv.gz", *sorted(stage.glob("*.csv")), stage / "summary.json"]:
            path.replace(output/path.name)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse",required=True,type=Path)
    parser.add_argument("--fine",type=Path)
    parser.add_argument("--fine-seeds",nargs="+",type=int,default=list(SEEDS))
    parser.add_argument("--archive-budget-audit",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    if (not args.fine_seeds or len(set(args.fine_seeds))!=len(args.fine_seeds)
            or any(s not in SEEDS for s in args.fine_seeds)):
        parser.error("Use distinct campaign seeds")
    result=run(args.coarse,args.fine,args.output,args.archive_budget_audit,args.fine_seeds)
    print({k:v["coevals_per_method"] for k,v in result["resolutions"].items()})
