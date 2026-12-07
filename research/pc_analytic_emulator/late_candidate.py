"""Train, serve, and test a photon-budget and neutral-structure residual emulator.

The serving entry point accepts native arrays and a frozen v2 prediction. It
can instead run the archived v2 transfer adapter on the native snapshot.
Only fit/evaluate open teacher files. Every split is assigned by seed.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from research.pc_analytic.absorption import absorbed
from research.pc_analytic_emulator import late_first_shell as first
from research.pc_analytic_emulator.late_budget import budget_features, fit_budget, predict_neutral_mass
from research.pc_analytic_emulator.late_neutral import SpatialFit, redistribute
from research.pc_analytic_emulator.late_voxels import VoxelFit, voxel_delta
from research.pc_analytic_emulator.late_validation import score_snapshot, summarize_snapshots
from research.pc_analytic_emulator.predict import FIELD_ARRAYS, _read_inputs, _saved_ledger


SCALARS = ("predicted_absorbed_photons", "predicted_unabsorbed_photons", "absorption_efficiency")
SCHEMA = "late-neutral-1"
# Tied to the published L256 v2 low-k calibration and its physical opacity.
LOWK_HASH = "a49f789681ebfdc1a9a5901f15b6f4e4aa440c8af2a81a09c49a6c7c3a9d8cd0"
OPACITY_PREFACTOR = 1.7309929927226386
SPLITS = ("train", "validation", "blind", "regression")
DIAGNOSTIC_SEED = 95417


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hash_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_json(path, data, *, immutable=False):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=dest.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
        if immutable:
            try:
                os.link(tmp, dest)
            except FileExistsError:
                if tmp.read_bytes() != dest.read_bytes():
                    raise ValueError(f"Different frozen model at {dest}; choose a new output")
        else:
            os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def code_version():
    folder = Path(__file__).parent
    return {name: sha(folder / name) for name in (
        "late_candidate.py", "late_budget.py", "late_neutral.py", "late_first_shell.py", "late_validation.py", "late_voxels.py")}


def manifest_rows(path):
    path = Path(path).resolve()
    spec = read(path)
    membership = {}
    initials = {}
    keys = set()
    records = []
    for raw in spec["records"]:
        row = dict(raw)
        seed, z, split = row["seed"], row["redshift"], row["split"]
        if (type(seed) is not int or seed <= 0 or not math.isfinite(z) or z < 0 or split not in SPLITS
                or (seed == DIAGNOSTIC_SEED and split != "regression")
                or membership.setdefault(seed, split) != split or (seed,z) in keys):
            raise ValueError("Invalid snapshot, cross-split seed, or repeated snapshot")
        keys.add((seed,z))
        if "initial_conditions_sha256" in row:
            initial = row["initial_conditions_sha256"]
            if (not isinstance(initial,str) or len(initial) != 64
                    or initials.setdefault(seed,initial) != initial):
                raise ValueError("Invalid or inconsistent seed initial conditions")
        for kind in ("native", "pc_teacher", "emulator"):
            row[kind] = (path.parent / row[kind]).resolve()
        records.append(row)
    if len(set(initials.values())) != len(initials):
        raise ValueError("Distinct seeds share the same initial conditions")
    if not records or not math.isfinite(spec["box_len"]) or spec["box_len"] <= 0:
        raise ValueError("Empty or invalid experiment")
    design = sorted((r["seed"],float(r["redshift"]),r["split"]) for r in records)
    return spec, sorted(records, key=lambda r:(r["seed"],-r["redshift"])), hash_json(design)


def snapshot_identity(native, base, *, z, n, box, expected_seed=None):
    meta = read(native.with_name("native.json"))
    report = read(base.with_name("report.json"))
    opts = dict(meta["identity"]["inputs"])
    seed = opts.pop("random_seed")
    sim = dict(opts["simulation_options"])
    sim.pop("N_THREADS", None)
    opts["simulation_options"] = sim
    if (report["method"] != "frozen_l256_v2_resolution_transfer"
            or report["version_sha256"]["lowk_params.json"] != LOWK_HASH
            or not report["complete"] or not report["saved_field_photon_ledger"]["passed"]
            or report["teacher_calls_in_inference"] != 0 or (expected_seed is not None and seed != expected_seed)
            or meta["identity"]["redshift"] != z or report["redshift"] != z
            or sim["HII_DIM"] != n or sim["BOX_LEN"] != box or report["box_len_cMpc"] != box
            or report["field_sha256"] != sha(base)
            or report["native_physics"]["sha256"] != sha(native.with_name("native.json"))
            or not report["native_physics"]["native_array_hashes_verified"]):
        raise ValueError("Snapshot, geometry, or frozen v2 provenance mismatch")
    identity = {"native_physics": hash_json(opts), "v2": report["version_sha256"],
                "v2_transfer_sha256": report["implementation_sha256"],
                "native_extension_sha256": meta["identity"]["extension_sha256"]}
    return identity, meta, seed


def snapshot(native, base, *, z, n, box, expected_seed=None):
    identity, meta, seed = snapshot_identity(native, base, z=z, n=n, box=box, expected_seed=expected_seed)
    inputs, _ = _read_inputs(native)
    if inputs["source"].shape != (n,n,n):
        raise ValueError("Native cube differs from declared geometry")
    with np.load(base, allow_pickle=False) as saved:
        for key, a in inputs.items():
            archive_key = "native_es_xhi" if key == "native_es_xHI" else key
            if (hashlib.sha256(np.ascontiguousarray(a)).hexdigest() != meta["array_sha256"][archive_key]
                    or not np.array_equal(a, saved[key])):
                raise ValueError(f"Unpaired inputs for {key}")
        pred = {key:saved[key] for key in (*FIELD_ARRAYS, *SCALARS)}
    return identity, inputs, pred, seed


def labeled(row, n, box):
    for name, expected in row.get("sha256", {}).items():
        if name in ("native", "pc_teacher", "emulator") and sha(row[name]) != expected:
            raise ValueError(f"File changed since manifest verification: {row[name]}")
    identity, inp, base, _ = snapshot(row["native"], row["emulator"], z=row["redshift"], n=n, box=box,
                                      expected_seed=row["seed"])
    with np.load(row["pc_teacher"], allow_pickle=False) as truth:
        if any(not np.array_equal(truth[k], value) for k,value in inp.items()):
            raise ValueError("Teacher does not use the same native arrays")
        target = truth["teacher_xHI"]
    if (target.shape != (n,n,n) or not np.isfinite(target).all() or np.min(target)<0 or np.max(target)>1):
        raise ValueError("Invalid reference neutral field")
    return identity, inp, base, target


def local_bound(source, capacity, z, box):
    norm = np.mean(capacity, dtype=np.float64)
    atoms = capacity / norm
    opacity = OPACITY_PREFACTOR * (1+z)**2 * box / len(capacity)
    return np.clip(1 - absorbed(source/norm, atoms, opacity / 2) / atoms, 0., 1.)


def late_weight(q):
    t = np.clip((.30-q) / .15, 0., 1.)
    return float(t*t*(3.-2.*t))


def fit_spatial(shapes):
    """Damp the linearized correction before applying cellwise bounds."""
    spatial = shapes.fit(lowk_weight=0.1)
    spatial["weights"] = (0.5 * np.asarray(spatial["weights"])).tolist()
    return spatial


def fit_heads(samples, box_len):
    """Fit from independent training (native, baseline, teacher, seed, redshift) tuples."""
    box = box_len
    shapes = SpatialFit()
    voxels = VoxelFit()
    features, means, endpoints, ids, shell_rows = [], [], [], [], []
    for inp, base, target, seed, redshift in samples:
        source, cap, es = (inp[k] for k in ("source","capacity","native_es_xHI"))
        neutral = base["xHI"]
        feat = budget_features(source, cap, es, neutral)
        qtarget = float(np.sum(cap*target, dtype=np.longdouble)/np.sum(cap,dtype=np.longdouble))
        features.append(feat)
        means.append(qtarget)
        endpoints.append(not np.any(target))
        ids.append(seed)
        if feat[0] < .30 and np.any(target):
            voxels.add(source, cap, es, neutral, target, box)
            shapes.add(source, cap, es, neutral, target, box,
                       upper=local_bound(source,cap,redshift,box))
        if first.KNOTS[0] < feat[0] < first.KNOTS[-1]:
            density = cap / np.mean(cap,dtype=np.float64)
            coeff = first.training_row(feat[0], neutral, density, local_bound(source,cap,redshift,box), target)
            if coeff is not None:
                shell_rows.append(coeff)
    return {"spatial":fit_spatial(shapes), "voxels":voxels.fit(),
            "budget":fit_budget(features, means, endpoints, ids), "first_shell_gains":first.fit(shell_rows)}


def fit(manifest, model):
    spec, records, design = manifest_rows(manifest)
    train = [r for r in records if r["split"] == "train"]
    seeds = sorted({r["seed"] for r in train})
    if len(seeds) < 2:
        raise ValueError("Fit requires independent training seeds")
    n, box = spec["dimension"], spec["box_len"]
    pinned = None

    def training_samples():
        nonlocal pinned
        for row in train:
            identity, inp, base, target = labeled(row,n,box)
            if pinned is not None and pinned != identity:
                raise ValueError("Training snapshots mix physics or base-model versions")
            pinned = identity
            yield inp, base, target, row["seed"], row["redshift"]

    heads = fit_heads(training_samples(),box)
    artifact = {"schema":SCHEMA, "implementation":code_version(), "identity":pinned, "dimension":n,
                "box_len":box, "design_sha256":design, "manifest_sha256":sha(manifest),
                "training_seeds":seeds, "training_snapshots":len(train), **heads}
    write_json(model, artifact, immutable=True)
    return artifact


def predict(model, inputs, baseline, *, redshift, box_len):
    """Apply the trained heads to the frozen prediction without labels or a teacher callable."""
    if model["schema"] != SCHEMA or model["box_len"] != box_len or not np.isfinite(redshift) or redshift<0:
        raise ValueError("Unexpected candidate or geometry")
    src, cap, es = (inputs[k] for k in ("source","capacity","native_es_xHI"))
    if cap.shape != (model["dimension"],)*3:
        raise ValueError("Use the model trained at this resolution")
    neutral = baseline["xHI"]
    features = budget_features(src, cap, es, neutral)
    q = features[0]
    w = late_weight(q)
    if not w:
        gain = np.interp(q, first.KNOTS, model["first_shell_gains"])
        if not gain:
            return dict(baseline)
        upper = local_bound(src,cap,redshift,box_len)
        delta = gain*first.direction(neutral,cap/np.mean(cap,dtype=np.float64),upper)
        ions = baseline["xHII"] - delta
        return dict(baseline, xHII=ions, xHI=1.-ions)

    # Predict the total neutral mass first and constrain it by available
    # photons and the unavoidable on-site source absorption.
    photons = np.sum(src,dtype=np.longdouble)
    atoms = np.sum(cap,dtype=np.longdouble)
    target = predict_neutral_mass(model["budget"], features)
    upper = local_bound(src,cap,redshift,box_len)
    cap_mean = float(np.sum(cap*upper,dtype=np.longdouble)/atoms)
    target = min(target, cap_mean)
    lower = max(0.,float(1.-photons / atoms))
    if target + 1e-14 < lower:
        raise FloatingPointError("Predicted neutral mass incompatible with local absorption bound")
    target = max(target, lower)
    if target == 0.:
        corrected = np.zeros_like(neutral, dtype=np.float64)
    else:
        corrected = redistribute(model["spatial"],src,cap,es,neutral,box_len,
                                 target_neutral_mass=target,upper=upper,
                                 voxel=voxel_delta(model["voxels"],src,cap,es,neutral,box_len))
    ions = w*(1.-corrected) + (1.-w)*baseline["xHII"]
    # Use the independently predicted budget, including the same taper as the
    # field; auditing the resulting field later can therefore detect a mismatch.
    absorbed_new = min(photons,atoms,max(np.longdouble(0.),atoms*(1.-np.longdouble(target))))
    unabsorbed = w*(photons-absorbed_new) + (1.-w)*np.longdouble(baseline["predicted_unabsorbed_photons"])
    absorbed_count = min(photons,atoms,max(np.longdouble(0.),photons-unabsorbed))
    scalar = float(absorbed_count)
    if np.longdouble(scalar)>min(photons,atoms):
        scalar = float(np.nextafter(scalar,0.))
    return dict(baseline, xHI=1.-ions, xHII=ions, predicted_unabsorbed_photons=float(unabsorbed),
                predicted_absorbed_photons=scalar,
                absorption_efficiency=scalar/float(min(atoms,photons)) if photons else 1.)


def load_model(path):
    model = read(path)
    if model["schema"] != SCHEMA or model["implementation"] != code_version():
        raise ValueError("Candidate implementation changed after calibration")
    return model


def evaluate(manifest, model, split, output):
    spec, rows, design = manifest_rows(manifest)
    m = load_model(model)
    if (design != m["design_sha256"] or m["manifest_sha256"] != sha(manifest)
            or m["dimension"] != spec["dimension"] or m["box_len"] != spec["box_len"]):
        raise ValueError("Different split membership or geometry from frozen experiment")
    selected = [r for r in rows if r["split"] == split]
    if not selected:
        raise ValueError(f"No snapshots in {split}")
    scored = []
    for row in selected:
        identity, inp, base, truth = labeled(row, spec["dimension"], spec["box_len"])
        if m["identity"] != identity:
            raise ValueError("Evaluation physics or v2 version differs from training")
        em = predict(m,inp,base,redshift=row["redshift"],box_len=spec["box_len"])
        def score(p):
            return score_snapshot(inp["source"], inp["capacity"], truth, p["xHI"], box_len=spec["box_len"],
                                  unabsorbed_photons=p["predicted_unabsorbed_photons"], predicted_xHII=p["xHII"])
        scored.append({"seed":row["seed"],"redshift":row["redshift"],"baseline":score(base),"candidate":score(em)})
    report = summarize_snapshots(scored, expected_pairs={(r["seed"],r["redshift"]) for r in selected})
    report.update(split=split, design_sha256=design, model_sha256=sha(model), manifest_sha256=sha(manifest),
                  frozen_before_scoring=True, teacher_calls_in_inference=0, snapshots=scored)
    write_json(output,report)
    return report


def serve(model, native, baseline, v2_release, redshift, output):
    native, output = Path(native), Path(output)
    if output.exists():
        raise FileExistsError(output)
    m = load_model(model)
    output.parent.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        if baseline is None:
            from highres_transfer import run_transfer
            tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            if native.name != "source.npz":
                raise ValueError("Native v2 transfer expects a native snapshot source.npz")
            run_transfer(v2_release,native.parent,tmp/"v2",redshift=redshift,box_len=m["box_len"])
            baseline = tmp/"v2"/"fields.npz"
        ident, inp, base, seed = snapshot(native,Path(baseline),z=redshift,n=m["dimension"],box=m["box_len"])
        if ident != m["identity"]:
            raise ValueError("Native physics or v2 prediction differs from training")
        pred = predict(m,inp,base,redshift=redshift,box_len=m["box_len"])
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=output.parent)))
        folder = tmp/"prediction"
        folder.mkdir()
        fields = folder/"fields.npz"
        np.savez_compressed(fields,**inp,**{key:pred[key] for key in (*FIELD_ARRAYS,*SCALARS)})
        report = dict(complete=True,method=SCHEMA,seed=seed,redshift=redshift,
                      model_sha256=sha(model),teacher_calls_in_inference=0,field_sha256=sha(fields),
                      raw_and_latent_fields="Frozen v2 spatial head before residual corrections.",
                      saved_field_photon_ledger=_saved_ledger(fields,inp))
        write_json(folder/"report.json",report)
        folder.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="action")
    for name in ("fit","evaluate","predict"):
        p = sub.add_parser(name)
        p.add_argument("--model",type=Path,required=True)
        if name != "predict":
            p.add_argument("--manifest",type=Path,required=True)
        if name != "fit":
            p.add_argument("--output",type=Path,required=True)
        if name == "evaluate":
            p.add_argument("--split",choices=("validation","blind","regression"),required=True)
        if name == "predict":
            p.add_argument("--native",type=Path,required=True)
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument("--baseline",type=Path)
            group.add_argument("--v2-release",type=Path)
            p.add_argument("--redshift",type=float,required=True)
    a = parser.parse_args()
    if a.action == "fit":
        fit(a.manifest,a.model)
    elif a.action == "evaluate":
        if not evaluate(a.manifest,a.model,a.split,a.output)["passed"]:
            raise SystemExit(2)
    else:
        serve(a.model,a.native,a.baseline,a.v2_release,a.redshift,a.output)


if __name__ == "__main__":
    main()
