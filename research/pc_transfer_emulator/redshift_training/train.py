"""Fit two opacity responses from the same seed and the same collision budget."""
import argparse
import errno
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research.pc_transfer_emulator.gadi_campaign.protocol import redshifts
from research.pc_transfer_emulator.opacity_network import run as opacity

LATE = (7., 6.5, 6.25, 6.)
BUDGET = 54_888


def quotas(capacity, budget):
    """Allocate equally across contributing snapshots, redistributing unused quota."""
    if budget <= 0 or sum(capacity.values()) < budget:
        raise ValueError(f"Requested {budget} interactions, available {sum(capacity.values())}")
    chosen = dict.fromkeys(capacity, 0)
    remaining = budget
    while remaining:
        active = [z for z in capacity if chosen[z] < capacity[z]]
        quotient, extra = divmod(remaining, len(active))
        for i, z in enumerate(active):
            take = min(capacity[z] - chosen[z], quotient + int(i < extra))
            chosen[z] += take
            remaining -= take
    return chosen


def file_hash(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def read_samples(samples, seed, epochs):
    records, sources = {}, []
    for z in epochs:
        relative = Path(f"seed{seed}") / f"z{z:g}.npz"
        path = samples / relative
        with np.load(path, allow_pickle=False) as f:
            if f["seed"].item() != seed or f["z"].item() != z:
                raise ValueError(f"Seed or redshift mismatch in {path}")
            t, y = (np.asarray(f[key], dtype=float) for key in ("t", "correction"))
            metadata = {k: f[k].item() for k in ("eligible", "crossings", "collector_sha256",
                                                 "native_sha256") if k in f}
        if (t.ndim != 1 or y.shape != t.shape or not np.all(np.isfinite(t))
                or not np.all(np.isfinite(y)) or np.any((t < 0) | (t > 1))):
            raise ValueError(f"Invalid opacity interactions in {path}")
        records[z] = (t, y)
        sources.append(dict(z=z, path=str(relative), sha256=file_hash(path), available=len(t),
                            **metadata))
    return records, sources


def fit_arm(records, seed, epochs, budget):
    counts = quotas({z: len(records[z][0]) for z in epochs}, budget)
    features, responses, provenance = [], [], []
    for z, size in counts.items():
        t, y = records[z]
        if size:
            # Identical random ordering of an overlapping snapshot in both arms.
            rng = np.random.default_rng([seed, round(1000 * z)])
            indices = np.sort(rng.permutation(len(t))[:size])
            features.append(t[indices])
            responses.append(y[indices])
        provenance.append(dict(z=z, available=len(t), selected=size))
    t_fit = np.concatenate(features)
    model = opacity.fit(t_fit, np.concatenate(responses))
    knot_values = opacity.basis(np.r_[0., opacity.KNOTS, 1.]) @ model["coefficients"]
    if not np.all((knot_values > 0.) & (knot_values < 1.)):
        raise ValueError("Fitted opacity response outside the deployment range")
    model.update(train_seed=seed, train_epochs=[z for z in epochs if counts[z]],
                 provenance=provenance)
    return model, dict(snapshots=provenance, interactions=model["samples"],
                       loss=model["loss"], opacity_histogram=np.histogram(
                           t_fit, bins=16, range=(0., 1.))[0].tolist())


def check_existing(output, design):
    saved = json.loads((output / "training.json").read_text())
    if saved["design"] != design:
        raise ValueError(f"Existing fit at {output} uses different input data or design")
    for arm in ("late", "full"):
        if file_hash(output / arm / "model.json") != saved["arms"][arm]["model_sha256"]:
            raise ValueError(f"Existing {arm} model fails its checksum at {output}")
    return saved


def train(samples, output, seed=34791, budget=BUDGET):
    epochs = redshifts()
    records, sources = read_samples(samples, seed, epochs)
    design = dict(schema=1, train_seed=seed, interaction_budget=budget, sources=sources,
                  late_redshifts=list(LATE), full_redshifts=list(epochs))
    if (output / "training.json").is_file():
        return check_existing(output, design)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "fits"
        arms = {}
        for arm, zs in (("late", LATE), ("full", epochs)):
            model, arms[arm] = fit_arm(records, seed, zs, budget)
            if arm == "full" and not set(model["train_epochs"]).difference(LATE):
                raise ValueError("Full-history arm has no informative samples outside the late arm")
            path = staged / arm / "model.json"
            opacity.write(path, model)
            arms[arm]["model_sha256"] = file_hash(path)
        report = dict(design=design, arms=arms)
        opacity.write(staged / "training.json", report)
        try:
            staged.rename(output)
        except OSError as err:
            if err.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            return check_existing(output, design)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=34791)
    args = parser.parse_args()
    report = train(args.samples, args.output, args.seed)
    for arm, summary in report["arms"].items():
        contributing = sum(row["selected"] > 0 for row in summary["snapshots"])
        print(f"{arm}: {summary['interactions']} interactions, {contributing} redshifts, "
              f"training loss {summary['loss']:.6g}, model {summary['model_sha256']}")


if __name__ == "__main__":
    main()
