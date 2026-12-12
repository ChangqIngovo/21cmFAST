"""Train and serve the native spatial corrections on the same Gadi splits as the parent CNN."""

import argparse
import importlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import island_distilled_emulator as cnn
from . import island_trajectory_data as history
from . import island_v3_gadi_data as data

# Architecture and four cumulative exposures selected on disjoint development seeds.
MODELS = {"trajectory": "island_latent_trajectory"}
PRIMARY = "trajectory"
CANDIDATE = "continuous"
STAGES = (8, 16, 24, 32)
FIT_SEEDS = tuple(data.SPLITS["train"][:-1])
SPECTRAL_SEEDS = tuple(data.SPLITS["train"][-1:])


def methods(output: Path) -> tuple[str, ...]:
    """Discover the paired trial only after the candidate checkpoint is published."""
    if (output / (CANDIDATE + ".json")).is_file():
        return (*MODELS, CANDIDATE)
    return tuple(MODELS)


def selected(output: Path) -> str:
    """Use the preregistered candidate in its own trial independently of test scores."""
    return CANDIDATE if CANDIDATE in methods(output) else PRIMARY


def module(name: str):
    """Return the native predictor for a registered spatial correction."""
    if name == CANDIDATE:
        name = PRIMARY
    return importlib.import_module("." + MODELS[name], __package__)


def job(seed, arm):
    """Identify the six training-seed/arm native trajectory receipts."""
    if seed not in FIT_SEEDS or arm not in data.ARMS:
        raise ValueError("Unregistered trajectory training case")
    return f"stages_{seed}_{arm}"


def paths(output: Path, seed: int, arm: str):
    """Give the output archive and its signed receipt for one trajectory."""
    folder = output / "trajectories" / job(seed, arm)
    return folder / "trajectory.npz", folder / "ready.json"


def acquire(
    output: Path,
    study: Path,
    work: Path,
    seed: int,
    arm: str,
    threads: int,
    *,
    reuse: Path | None = None,
):
    """Read genuine cumulative labels, replaying only up to the last missing exposure."""
    dest, receipt = paths(output, seed, arm)
    if receipt.is_file():
        return data.read_result(receipt)
    native, sha, ic = data.inputs(study, work, seed, data.LATE, arm)
    s, c = native["s"], native["c"]
    atoms = c.sum(dtype=np.longdouble)
    final, unabsorbed = data.reference(
        study, work, seed, data.LATE, arm, 1536, native, sha, ic
    )
    prior = data.training_prefixes(
        work, seed, arm, s, c, sha, ic, available_only=True, doses=STAGES[:-1]
    )
    known = {d: (x, r) for d, x, r in prior}
    missing = tuple(d for d in STAGES[:-1] if d not in known)
    ident = {
        "seed": seed,
        "arm": arm,
        "settings": [8, 1536, 32],
        "sha": sha,
        "ic": ic,
        "stages": list(STAGES),
        "s": data.teacher._digest(s),
        "c": data.teacher._digest(c),
        "kernel": data.teacher.solver.build_identity(source_cube_periods=8),
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    if reuse is not None:
        old, signed = paths(reuse, seed, arm)
        if old.is_file() and signed.is_file():
            info = data.read_result(signed)
            if (
                info["identity"] == ident
                and info["reference"] == str(work)
                and info["source"] == str(study)
            ):
                with (
                    NamedTemporaryFile(dir=dest.parent, delete=False) as tmp,
                    old.open("rb") as src,
                ):
                    shutil.copyfileobj(src, tmp)
                archived = Path(tmp.name)
                try:
                    record = history.read_trajectory(
                        archived, expected_sha256=info["sha256"]
                    )
                    if not np.array_equal(record["xhi_stages"][-1], final):
                        raise ValueError(
                            "Prior trajectory differs from the matched target"
                        )
                    archived.replace(dest)
                finally:
                    archived.unlink(missing_ok=True)
                data.teacher.write(
                    receipt,
                    data.signed({**info, "record": str(dest), "reused_from": str(old)}),
                )
                return
    if missing and np.any(s):
        replay = dest.parent / "early"
        replay.mkdir(exist_ok=True)
        data.teacher._solve_doses(
            s,
            c,
            data.LATE,
            data.GEOMETRY["box_len"],
            (8, 1536, 32),
            threads,
            replay,
            ident,
            folded=True,
            retain_doses=missing,
            stop_after=max(missing),
        )
        for d in missing:
            with np.load(
                replay / "prefix" / f"dose{d:02d}.npz", allow_pickle=False
            ) as cp:
                state, ions = json.loads(str(cp["state"])), cp["ions"]
            digest = state.pop("checksum")
            if (
                state["identity"] != ident
                or state["completed"] != d
                or data.teacher._checksum(state) != digest
                or state["ions_sha256"] != data.teacher._digest(ions)
            ):
                raise ValueError("Invalid early exposure checkpoint")
            known[d] = (
                1.0 - ions / c,
                float((state["escaped"] + state["pending"]) / atoms),
            )
    elif missing:
        known.update({d: (np.ones_like(c), 0.0) for d in missing})
    known[0] = (np.ones_like(c), 0.0)
    known[32] = (final, float(unabsorbed / atoms))
    stages = (0, *STAGES)
    data.teacher.archive(
        dest,
        seed=seed,
        arm=arm,
        s=s,
        c=c,
        stages=np.asarray(stages),
        xhi_stages=np.stack([known[d][0] for d in stages]),
        unabsorbed_per_H=np.asarray([known[d][1] for d in stages]),
        redshift=data.LATE,
        box_len=data.GEOMETRY["box_len"],
        periods=8,
        directions=1536,
        doses=32,
        fidelity="native_finite_pulse",
        native_sha256=sha,
        ic_sha256=ic,
    )
    digest = history._file_digest(dest)
    history.read_trajectory(dest, expected_sha256=digest)
    data.teacher.write(
        receipt,
        data.signed(
            {
                "record": str(dest),
                "sha256": digest,
                "source": str(study),
                "reference": str(work),
                "identity": ident,
                "replayed_exposures": list(missing),
            }
        ),
    )


def trajectories(output: Path):
    """Yield authenticated trajectories in registered seed/arm order."""
    for seed in FIT_SEEDS:
        for arm in data.ARMS:
            dest, receipt = paths(output, seed, arm)
            info = data.read_result(receipt)
            r = history.read_trajectory(dest, expected_sha256=info["sha256"])
            if (r["seed"], r["arm"], tuple(r["stages"])) != (seed, arm, (0, *STAGES)):
                raise ValueError("Wrong fitted native training trajectory")
            yield r


def fit(output: Path, spectral_rows: Callable, *, continuous: bool = False) -> None:
    """Fit one trajectory variant and a disjoint spectral readout."""
    name = CANDIDATE if continuous else PRIMARY
    api = module(name)
    parent = cnn.load(output / "emulator.json")
    if set(parent["training"]["seeds"]) != set(FIT_SEEDS):
        raise ValueError("Parent CNN does not use the registered pre-calibration seeds")
    raw = output / (name + "_uncalibrated.json")
    if not raw.is_file():
        api.save(
            raw,
            api.fit(
                parent,
                lambda: trajectories(output),
                training_seeds=FIT_SEEDS,
                stages=STAGES,
                epochs=40,
                directional=True,
                **({"continuous": True} if continuous else {}),
            ),
        )
    model = api.load(raw)
    if (
        model["parent"]["sha256"] != parent["sha256"]
        or set(model["training_seeds"]) != set(FIT_SEEDS)
        or tuple(model["stages"]) != STAGES
        or not model.get("directional")
        or bool(model.get("continuous")) != continuous
    ):
        raise ValueError(
            "Stored trajectory differs from expected parent CNN or seed split"
        )
    dest = output / (name + ".json")

    def calibration():
        seen = set()
        training_ics = {r["ic"] for r in parent["training"].get("cases", [])}
        for r in spectral_rows():
            if r["seed"] not in SPECTRAL_SEEDS or r["doses"] != 32:
                raise ValueError("Unregistered spectral calibration field")
            if r.get("ic") in training_ics:
                raise ValueError("Spectral calibration overlaps a training IC")
            seen.add((r["seed"], r["arm"]))
            yield r
        if seen != {(s, a) for s in SPECTRAL_SEEDS for a in data.ARMS}:
            raise ValueError("Both slope arms must enter the spectral calibration")

    if not dest.is_file():
        api.save(dest, api.calibrate(model, calibration(), regularization=0.002))
    fixed = api.load(dest)
    if (
        fixed["parent"]["sha256"] != parent["sha256"]
        or set(fixed["spectral_training_seeds"]) != set(SPECTRAL_SEEDS)
        or fixed.get("regularization") != 0.002
        or fixed["readout"] != model["readout"]
        or tuple(fixed["stages"]) != STAGES
        or not fixed.get("directional")
        or bool(fixed.get("continuous")) != continuous
    ):
        raise ValueError("Final spatial checkpoint has a different registered split")


def ready(output: Path, enabled: bool) -> bool:
    """Return whether all requested predictions have a fitted checkpoint."""
    if not (output / "emulator.json").is_file():
        return False
    if not enabled:
        return True
    cfg = output / "campaign.json"
    if (
        cfg.is_file()
        and data.read_result(cfg).get("continuous")
        and CANDIDATE not in methods(output)
    ):
        return False
    return all((output / (name + ".json")).is_file() for name in MODELS)


def adopt(output: Path, trained: Path, *, revision: str) -> None:
    """Verify and pin the exact native training weights in a paired validation run."""
    from . import island_distilled_gadi_train as standalone

    cfg = data.read_result(trained / "campaign.json")
    trial = bool(cfg.get("continuous"))
    if (
        not cfg.get("spatial")
        or cfg["revision"] != revision
        or trial != (CANDIDATE in methods(trained))
        or (
            (output / "campaign.json").is_file()
            and trial
            != bool(data.read_result(output / "campaign.json").get("continuous"))
        )
        or not standalone._done(trained)
    ):
        raise ValueError(
            "The specified standalone training run has different or incomplete weights"
        )
    for name in ("emulator", *methods(trained)):
        filename = name + ".json"
        want, _ = dispatch(trained / filename)
        if bool(want.get("continuous")) != (name == CANDIDATE):
            raise ValueError("Unexpected trajectory variant for " + filename)
        dest = output / filename
        if dest.exists():
            if dispatch(dest)[0]["sha256"] != want["sha256"]:
                raise ValueError(
                    "Validation directory already holds a different fitted checkpoint"
                )
        else:
            with NamedTemporaryFile(dir=output, delete=False) as f:
                f.write((trained / filename).read_bytes())
            Path(f.name).replace(dest)


def dispatch(path: Path):
    """Load an individual deployable model using the schema in its checkpoint."""
    schema = json.loads(path.read_text()).get("schema")
    if schema in ("native-distilled-completion-v1", "native-trajectory-completion-v1"):
        from . import island_completion_head as completion

        return completion.load(path), completion.predict
    if schema == cnn._SCHEMA:
        return cnn.load(path), cnn.predict
    for name in MODELS:
        api = module(name)
        if schema == api.SCHEMA:
            return api.load(path), api.predict
    raise ValueError(f"Unsupported spatial checkpoint schema {schema!r}")


def main(argv: list[str] | None = None) -> None:
    """Predict a native coeval into a portable NPZ with fitted xHI and its photon ledger."""
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("model", "input", "output"):
        parser.add_argument("--" + opt, type=Path, required=True)
    parser.add_argument("--redshift", type=float, required=True)
    parser.add_argument("--box-len", type=float, required=True)
    parser.add_argument("--periods", type=int, default=8)
    args = parser.parse_args(argv)
    if args.output.resolve() in (args.model.resolve(), args.input.resolve()):
        parser.error("Keep model and native inputs separate from forecast output")
    model, predict = dispatch(args.model)
    with np.load(args.input, allow_pickle=False) as native:
        keys = next(
            (
                p
                for p in (("s", "c"), ("source", "capacity"))
                if set(p) <= set(native.files)
            ),
            None,
        )
        if keys is None:
            parser.error("Native input must contain s,c or source,capacity")
        x, audit = predict(
            model,
            *(native[k] for k in keys),
            redshift=args.redshift,
            box_len=args.box_len,
            periods=args.periods,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as f:
        np.savez(f, xHI=x, diagnostics=json.dumps(audit, allow_nan=False))
    Path(f.name).replace(args.output)


if __name__ == "__main__":
    main()
