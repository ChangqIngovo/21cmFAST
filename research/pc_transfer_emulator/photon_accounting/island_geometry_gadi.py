"""Fit and compare a geometry-aware head inside the staged L256 trial."""

import fcntl
import json
from pathlib import Path

from . import island_spatial_gadi as spatial
from . import island_v3_gadi_data as data
from .island_pbs_submit import CONTROL_REVISION

NAME = "geometry"


def _controller_live(folder: Path) -> bool:
    lock = folder / "controller.lock"
    if lock.is_file():
        with lock.open("rb") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    return False


def _training_live(train: Path) -> bool:
    """Detect unfinished spatial training before preparing an independent fit."""
    from research.pc_transfer_emulator.fesc_validation.submit import current_job

    from . import island_pbs_recovery as recovery

    if _controller_live(train.parent):
        return True
    registry = train / "successor_jobs.json"
    if not registry.is_file():
        return False
    ids = []
    for attempts in json.loads(registry.read_text()).values():
        if not attempts or attempts[-1].get("ended"):
            continue
        latest = attempts[-1]
        if latest.get("job_id"):
            ids.append(latest["job_id"])
        elif current_job(latest):
            return True
    for start in range(0, len(ids), recovery.MAX_WORKERS):
        states = recovery._states(ids[start : start + recovery.MAX_WORKERS])
        if any(
            job and job["job_state"] not in ("F", "C", "X") for job in states.values()
        ):
            return True
    return False


def control_training(
    root: Path, output: Path, cfg: dict, *, additional_revisions=()
) -> bool:
    """Reuse an authenticated, completed spatial trial without changing its files.

    Only manifests, file existence and PBS state are checked on the login node.
    The adoption worker verifies the actual weights, ICs and training archives.
    """
    allowed = (cfg["revision"], *additional_revisions, CONTROL_REVISION)
    meta = output / "campaign.json"
    if meta.is_file():
        pinned = data.read_result(meta)
        if "control_revision" not in pinned:
            return False
        revisions = (pinned["control_revision"],)
        if revisions[0] not in allowed:
            raise ValueError("Unknown geometry control revision")
    elif (output / "train" / "campaign.json").is_file():
        return False
    else:
        revisions = allowed
    for revision in revisions:
        train = root / revision / "spatial-candidate" / "train"
        files = [
            train / name
            for name in (
                "campaign.json",
                "trained.json",
                "emulator.json",
                "trajectory.json",
                "continuous.json",
                "example_xHI.npz",
            )
        ] + [
            p
            for s in spatial.FIT_SEEDS
            for a in data.ARMS
            for p in spatial.paths(train, s, a)
        ]
        if not (train / "campaign.json").is_file():
            continue
        prior = data.read_result(train / "campaign.json")
        if (
            prior.get("continuous")
            and prior.get("spatial")
            and prior["revision"] == revision
            and (prior["study"], prior["archive"], prior["runtime"])
            == (cfg["study"], cfg["work"], cfg["runtime"])
        ):
            if not all(f.is_file() for f in files):
                if _training_live(train):
                    raise RuntimeError(
                        f"Spatial training is still active at {train}. Resume geometry after training completes."
                    )
                continue
            receipt = data.read_result(train / "trained.json")
            if Path(receipt["model"]) != train / "continuous.json":
                raise ValueError("Control receipt points to unexpected weights")
            cfg.update(control_revision=revision, trained=str(train))
            return True
    if meta.is_file():
        raise ValueError("Missing pinned spatial control training archive")
    return False


def _check(model, control):
    if (
        model.get("geometry", {}).get("control_sha256") != control["sha256"]
        or model["parent"]["sha256"] != control["parent"]["sha256"]
        or model["training_seeds"] != control["training_seeds"]
        or set(model["training_seeds"]) != set(spatial.FIT_SEEDS)
        or model["spectral_initial_conditions"]
        != control["spectral_initial_conditions"]
        or model.get("decoder") != "ordered-dose-v1"
        or not model.get("continuous")
    ):
        raise ValueError(
            "Geometry checkpoint differs from its registered continuous control"
        )


def _trajectories(trained, control):
    """Link signed trajectories to the nominal labels of this specific CNN."""
    nominal = {
        (case["seed"], case["arm"]): case
        for case in control["parent"]["training"]["cases"]
        if case["doses"] == 32 and case["redshift"] == data.LATE
    }
    for row in spatial.trajectories(trained):
        case = nominal.get((row["seed"], row["arm"]))
        if (
            not case
            or row["native_sha256"] != case["native_sha"]
            or row["ic_sha256"] != case["ic"]
            or row["directions"] != 1536
            or row["periods"] != 8
            or row["redshift"] != data.LATE
            or row["box_len"] != 256.0
            or case["xhi_sha256"] != data.teacher._digest(row["xhi_stages"][-1])
        ):
            raise ValueError("Geometry training trajectory differs from its control")
        yield row


def fit(output: Path, trained: Path):
    """Run in the adoption worker on the six training trajectories only."""
    from .island_geometry_model import build_l256

    api = spatial.module(spatial.CANDIDATE)
    control = api.load(output / "continuous.json")
    path = output / "geometry.json"
    if not path.is_file():
        model = build_l256(control, lambda: _trajectories(trained, control))
        _check(model, control)
        api.save(path, model)


def identity(output: Path, control: dict) -> str:
    """Check the model lineage before adopting any field score."""
    model = spatial.module(spatial.CANDIDATE).load(output / "geometry.json")
    _check(model, control)
    return model["sha256"]


def paired(rows, *, baseline=spatial.CANDIDATE, trial=NAME):
    """Count per-field gains and regressions under the original science gates."""

    def flags(row, name):
        d = row["methods"][name]
        gates = {**d["gates"], "source_response": d["response"]["pass"]}
        return {**gates, "all_field_gates": all(gates.values())}

    changes = {}
    for _case, row in rows:
        before, after = flags(row, baseline), flags(row, trial)
        for key in before:
            tally = changes.setdefault(key, {"gained": 0, "lost": 0, "unchanged": 0})
            if before[key] == after[key]:
                tally["unchanged"] += 1
            else:
                tally["gained" if after[key] else "lost"] += 1
    return changes
