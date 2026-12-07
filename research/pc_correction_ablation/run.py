"""Fit two native-only PC corrections and measure their separate and joint effects."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "pc_correction_ablation"

ARMS = ("baseline", "budget_only", "spatial_only", "joint")
PRODUCTS = ("heads.json", "rows.csv", "shells.csv", "summary.json")
SAMPLING_SEED = 4721


def train_heads(fit, weights, samples, load):
    """Only the supplied training rows are observed. Retain compact samples, not cubes."""
    from . import budget, spatial
    from research.pc_mass_diagnostic.paired import neutral_mass
    rng = np.random.default_rng(SAMPLING_SEED)
    budget_rows = []
    def observations():
        for sample in sorted(samples, key=lambda r: (r["seed"], -r["redshift"])):
            native, source, cap, teacher = load(sample)[:4]
            z = sample["redshift"]
            upper = fit.experiment.local_bound(source, cap, z, fit.gadi.BOX)
            baseline, _ = fit.network.predict(weights, native, source, cap, z, upper, box_len=fit.gadi.BOX)
            record = budget.observe(native, source, cap, z, upper, neutral_mass(baseline, cap))
            budget_rows.append((record, neutral_mass(teacher, cap)))
            yield spatial.observe(native, source, cap, z, upper, baseline, teacher, rng=rng)
            if len(budget_rows) % 10 == 0:
                print(f"Sampled training snapshot {len(budget_rows)}/{len(samples)}", flush=True)
    spatial_head = spatial.fit(observations())
    if len(budget_rows) != len(samples):
        raise ValueError("Incomplete or repeated training pass")
    return dict(spatial=spatial_head, budget=budget.fit(budget_rows))


def predict_arms(fit, weights, heads, native, source, cap, z, upper):
    """Four native-only fields at two independently predicted photon inventories."""
    from . import budget, spatial
    from research.pc_mass_diagnostic.paired import neutral_mass
    box = fit.gadi.BOX
    original, reserve = fit.network.predict(weights, native, source, cap, z, upper, box_len=box)
    mass = neutral_mass(original, cap)
    yield "baseline", original, reserve
    observed = budget.observe(native, source, cap, z, upper, mass)
    target, new_reserve = budget.predict(heads["budget"], observed)
    if target == mass:
        adjusted = original
    elif target == 0.:
        adjusted = np.zeros_like(original)
    else:
        adjusted = fit.network.field.predict(weights["field"], native, source, cap, z, upper,
                                             box_len=box, target=target)
    yield "budget_only", adjusted, new_reserve
    yield "spatial_only", spatial.predict(heads["spatial"], native, source, cap, z, upper, original, mass), reserve
    yield "joint", spatial.predict(heads["spatial"], native, source, cap, z, upper, adjusted, target), new_reserve


def score(fit, weights, heads, sample, data, split, reference):
    from research.pc_mass_diagnostic import run as replay
    native, source, cap, teacher = data[:4]
    seed, z = replay.key(sample)
    exp = fit.experiment
    upper = exp.local_bound(source, cap, z, fit.gadi.BOX)
    truth_components = exp._components(teacher)
    # No bounded native prediction can put these teacher cells above the threshold.
    outside_bound = int(np.count_nonzero((teacher > .9) & (upper <= .9)))
    rows, shells = [], []
    before = None
    for arm, field, reserve in predict_arms(fit, weights, heads, native, source, cap, z, upper):
        field = exp.bounded_field(field, upper)
        if not np.isfinite(reserve) or reserve < 0:
            raise ValueError(f"Nonphysical independent photon reserve: {seed}, z={z}, {arm}")
        method = exp.METHOD if arm == "baseline" else arm
        metrics = exp._score(method, field, reserve, native, source, cap, teacher, upper,
                             fit.gadi.BOX, teacher_components=truth_components, include_shells=True)
        bands = metrics.pop("spectral_shells")
        if arm == "baseline":
            replay.check_replay(metrics, reference, (seed, z))
            before = field
        context = dict(split=split, seed=seed, z=z, arm=arm)
        rows.append(dict(**context, **metrics, core_unreachable_local_bound=outside_bound,
                         **replay.transitions(teacher, before, field)))
        shells.extend(dict(**context, acceptance_band=b["band"] == exp.late_validation.BANDS[0], **b)
                      for b in bands)
    return rows, shells


def summarize(rows_path):
    from research.pc_analytic_emulator.late_campaign.neural_runtime import sampling_compare as compare
    with rows_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = {}
    for group, split in (("development_full", "development"), ("development_late", "development"),
                         ("in_sample_fixed_late", "in_sample")):
        selected = [r for r in rows if r["split"] == split and
                    (group != "development_late" or 6.1 <= float(r["z"]) <= 6.9)]
        arms = {}
        for arm in ARMS:
            part = [r for r in selected if r["arm"] == arm]
            epochs = [compare.epoch(r) for r in part]
            stats = compare.summarize(12, group, epochs)
            for key in ("core_fn", "core_fp", "core_unreachable_local_bound", "recovered_fn",
                        "persistent_fn", "new_fn", "removed_fp", "new_fp"):
                stats[key] = sum(int(r[key]) for r in part)
            # Keep the strict all-epoch decision distinct from a mean error or a joint pass count.
            stats["all_epochs_passed"] = bool(epochs) and all(
                r["original_passed"] and r["ledger_passed"]
                and (r["nonempty_core_pass_95"] if r["core_teacher"] else r["core_fp"] == 0)
                and (r["nonzero_shells_pass_5pct"] if r["teacher_mass"] > 0 else r["predicted_mass"] == 0)
                for r in epochs)
            arms[arm] = stats
        groups[group] = arms
    return groups


def run(root, baseline_root, output):
    # The sampling runtime and its physics must come from the original immutable run.
    code = (root / "code").resolve()
    sys.path.insert(0, str(code))
    from research.pc_analytic_emulator.late_campaign.neural_runtime import sampling_fit as fit
    from research.pc_mass_diagnostic import paired, run as replay
    from . import budget, spatial
    if fit.CODE_ROOT.resolve() != code:
        raise ValueError(f"Expected frozen sampling runtime at {code}")
    archive = fit.archive
    folder = root / "fits/n12"
    manifest, train, dev, _ = fit.inputs_for(root, baseline_root, 12)
    _, fit_hash = fit.sealed_file(root, "fit_12", "fits/n12/outputs.json")
    if archive.read(folder/"inputs.json") != manifest or archive.read(folder/"outputs.json") != fit.output_receipt(folder):
        raise ValueError("Paired fields or baseline results differ from the frozen 12-seed fit")
    weights = archive.read(folder/"model.json")
    origin = weights.pop("training_provenance")
    weight_hash = weights.pop("weights_sha256")
    if (fit.experiment._digest(weights) != weight_hash or origin["train_seeds"] != manifest["train_seeds"]
            or origin["training_code_sha256"] != manifest["training_code_sha256"]
            or origin["physics_identity"] != manifest["physics_identity"] or origin["fit_options"] != {}):
        raise ValueError("Frozen baseline model weights or training provenance differ")
    train_seeds = {row["seed"] for row in train}
    if train_seeds != set(manifest["train_seeds"]) or fit.DEV_SEED in train_seeds or {r["seed"] for r in dev} != {fit.DEV_SEED}:
        raise ValueError("Development data leaked into training or training coverage changed")
    controls = [r for r in train if r["seed"] in fit.BASE_SEEDS and r["redshift"] in fit.IN_SAMPLE_Z]
    ref_dev = replay.reference_rows(folder/"rows.csv", {(fit.DEV_SEED,z) for z in fit.gadi.EVAL_EPOCHS}, "development")
    ref_train = replay.reference_rows(folder/"training_late.csv",
                                      {(s,z) for s in fit.BASE_SEEDS for z in fit.IN_SAMPLE_Z}, "in_sample")
    provenance = dict(baseline_fit_sha256=fit_hash, baseline_weights_sha256=weight_hash,
                      sampling_sources_sha256=manifest["source_code_sha256"],
                      input_records=manifest["records"], parent_protocol_sha256=manifest["parent_protocol_sha256"],
                      train_seeds=manifest["train_seeds"], training_snapshots=len(train),
                      development_seed=fit.DEV_SEED, spatial_sampling_seed=SAMPLING_SEED,
                      sources_sha256={k: archive.digest(Path(v)) for k,v in (
                          ("run", __file__), ("budget", budget.__file__), ("spatial", spatial.__file__),
                          ("replay", replay.__file__), ("mass", paired.__file__))})
    def receipt(directory):
        return dict(inputs=provenance, outputs={p: archive.digest(directory/p) for p in PRODUCTS})
    if output.exists():
        if archive.read(output/"outputs.json") != receipt(output):
            raise ValueError(f"Existing output differs from its models, inputs or reports: {output}")
        print(f"Verified existing ablation: {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = output.with_name("." + output.name + "-heads.json")
    def load_train(row):
        fit.verify_cache(row)
        return fit.load(row)
    if not checkpoint.exists():
        candidate = train_heads(fit, weights, train, load_train)
        fit.experiment.correction_eval.save_json(checkpoint, dict(
            inputs=provenance, heads=candidate, heads_sha256=fit.experiment._digest(candidate)))
    restored = archive.read(checkpoint)
    heads = restored["heads"]
    if restored["inputs"] != provenance or restored["heads_sha256"] != fit.experiment._digest(heads):
        raise ValueError(f"Training checkpoint does not match this run: {checkpoint}")
    rows, shells = [], []
    for split, samples, refs in (("development", dev, ref_dev), ("in_sample", controls, ref_train)):
        for sample in sorted(samples, key=lambda r: (r["seed"], -r["redshift"])):
            data = load_train(sample) if split == "in_sample" else fit.load(sample)
            scored, bands = score(fit, weights, heads, sample, data, split, refs[replay.key(sample)])
            rows.extend(scored)
            shells.extend(bands)
            print(f"Verified baseline and four arms: {sample['seed']} z={sample['redshift']:g}", flush=True)
    with TemporaryDirectory(dir=output.parent) as work:
        staged = Path(work)/"reports"
        staged.mkdir()
        shutil.copyfile(checkpoint, staged/"heads.json")
        replay.write_csv(staged/"rows.csv", rows)
        replay.write_csv(staged/"shells.csv", shells)
        summary = dict(complete=True, provenance=provenance, cell_threshold=.9,
                       min_precision_and_recall=.95, raw_and_normalized_low_k_tolerance=.05,
                       subsets=summarize(staged/"rows.csv"),
                       development_at_z6_25=[r for r in rows if r["split"] == "development" and r["z"] == 6.25])
        (staged/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
        (staged/"outputs.json").write_text(json.dumps(receipt(staged), indent=2)+"\n")
        staged.rename(output)
    checkpoint.unlink()
    print(f"Published correction ablation: {output}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline-root", "output"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    run(args.root.resolve(), args.baseline_root.resolve(), args.output.resolve())
