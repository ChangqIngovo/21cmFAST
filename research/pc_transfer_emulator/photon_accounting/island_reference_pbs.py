"""Queue the pinned reference calculations required to score the L256 spatial emulator."""

import json
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import island_distilled_gadi as distilled
from . import island_study_gadi as original
from . import island_successor_gadi as successor
from . import island_teacher_path_gadi as paths
from . import island_v3_gadi as v3

# These are the allocations of the pinned V3 workflow. Its folded transport
# worker takes the 32-CPU allocation already specified in its PBS script.
_BASELINE = "ncpus=16,mem=64GB,jobfs=8GB,walltime=24:00:00"
_CONTROLLED = "ncpus=4,mem=16GB,jobfs=8GB,walltime=24:00:00"


class ReferenceJobs(NamedTuple):
    """PBS tails for the training coevals and the independent validation archive."""

    training: list[str]
    validation: list[str]
    front: list[str]
    fields: dict[tuple, list[str]]
    training_fields: dict[tuple, list[str]]


def _unique(*groups):
    return sorted({j for group in groups for j in group if j})


def _check_v3_archives(work, late_only, *, training_ready=False, training_only=False):
    """Check retained companions of finished producers before submitting their consumers."""
    mode = "late" if late_only else "history"
    for phase in v3._plan(mode, v3.data.HISTORY_SEEDS):
        for task in phase:
            op = task[0]
            if op not in ("transport", "native"):
                continue
            if training_only and task[1] not in v3.data.SPLITS["train"]:
                continue
            if training_ready and task[1] in v3.data.SPLITS["train"]:
                continue
            if (
                op == "transport"
                and task[1] in v3.data.HISTORY_SEEDS
                and task[-1] == 384
            ):
                _, seed, z, arm, _ = task
                matched = (
                    work
                    / "matched_history"
                    / "native"
                    / f"fid_{arm}"
                    / f"seed{seed}"
                    / f"z{z:g}"
                )
                original._matched_archive_exists(matched)
            receipt = v3._receipt(work, task)
            if not receipt.is_file():
                continue
            row = v3.data.read_result(receipt)
            if op == "native":
                if (row["seed"], row["scenario"], row["epochs"]) != (
                    task[1],
                    task[2],
                    list(v3.data.EPOCHS),
                ):
                    raise ValueError(f"Unexpected native history at {receipt}")
                required = ["native_run.json"]
                for z in row["epochs"]:
                    required.extend((f"z{z:g}.json", f"z{z:g}.npz"))
            else:
                ident = row["identity"]
                if (ident["commit"], ident["case"], ident["settings"]) != (
                    work.name,
                    v3._name(task),
                    [8, task[-1], 32],
                ):
                    raise ValueError(f"Unexpected angular reference at {receipt}")
                if row["method"] == "exact_zero_emission":
                    continue
                if row["method"] != "folded_transport":
                    raise ValueError(f"Unknown angular reference method at {receipt}")
                required = ["checkpoint.npz"]
            for name in required:
                if not (receipt.parent / name).is_file():
                    raise FileNotFoundError(receipt.parent / name)


class _ReferenceQueue:
    """Pass only physical dependencies unless a concurrency limit is requested."""

    def __init__(self, lanes):
        self.lanes = lanes
        self.tails = []

    def submit(self, launch, parents):
        wait_for = (
            self.tails.pop(0) if self.lanes and len(self.tails) == self.lanes else None
        )
        job = launch(_unique(parents, [wait_for]))
        if self.lanes:
            self.tails.append(job)
        return [job]


def _submit_v3(repo, study, work, cfg, task, deps):
    op = task[0]
    name = v3._name(task)
    env = {
        "PCV3_WORK": str(work),
        "PCV3_STUDY": str(study),
        "PCV3_PARENT": cfg["parent"],
        "PCV3_TASK": name,
    }
    if cfg["controlled_development_reference"]:
        env["PC_ISLAND_V3_DEVREF"] = cfg["controlled_development_reference"]
    if op == "transport":
        record = {"starting_dose": v3.completed_doses(work, name)}
        resources = None
    else:
        record = {}
        resources = _CONTROLLED if op == "controlled" else _BASELINE
    return successor._launch(
        repo,
        work.name,
        work,
        name,
        v3.SCRIPT,
        env,
        deps,
        registry="jobs",
        lock_name="submit",
        record_fields=record,
        check_dependencies=True,
        resources=resources,
    )


def _plan_v3(
    repo,
    study,
    work,
    original_jobs,
    queue,
    late_only,
    *,
    labels_only=False,
    training_ready=False,
    training_only=False,
):
    cfg = v3._manifest(study, work)
    with successor._lock(work, "submit"):
        path = work / "campaign.json"
        if path.is_file() and not os.getenv("PC_ISLAND_V3_DEVREF"):
            cfg["controlled_development_reference"] = successor._read(path)[
                "controlled_development_reference"
            ]
        successor._pin(path, cfg)

    def run(task, deps):
        if v3._complete(work, task):
            return []
        return queue.submit(
            lambda wait: _submit_v3(repo, study, work, cfg, task, wait), deps
        )

    def prior(seed, arm, order):
        job = original_jobs.get(v3.data.prior.prospective_name(seed, arm, order))
        return [job] if job else []

    pairs = [(seed, arm) for seed in v3.data.DEVELOPMENT for arm in v3.data.ARMS]
    train = [(s, a) for s, a in pairs if s in v3.data.SPLITS["train"]]
    validation = [(s, a) for s, a in pairs if s in v3.data.SPLITS["validation"]]
    if training_ready:
        # The response weights and their six authenticated training trajectories
        # suffice for the residual. Do not request separate parent transports.
        train, pairs = [], validation
    if training_only:
        pairs = train
    inputs, late_labels = {}, {}
    for seed, arm in pairs:
        folder = (
            study
            / "prospective"
            / "native"
            / f"fid_{arm}"
            / f"seed{seed}"
            / f"z{v3.data.LATE:g}"
        )
        # Either original angular run produces the same matched coeval before its
        # transport. Use an existing coeval immediately; otherwise the 384 job
        # guarantees its availability.
        src = [] if original._matched_archive_exists(folder) else prior(seed, arm, 384)
        labels = run(("transport", seed, v3.data.LATE, arm, 1536), src)
        inputs[seed, arm] = _unique(src, labels)
        late_labels[seed, arm] = _unique(inputs[seed, arm], prior(seed, arm, 384))
    training = {pair: inputs[pair] for pair in train}
    if training_only:
        return training, [], {}
    fitting = _unique(*(late_labels[pair] for pair in train))
    if labels_only:
        lock = []
    elif not (work / "selection.json").is_file():
        # The incumbent uses archived 96/384 labels. The other candidates fit
        # on 384/1536 training pairs. The lock audits all registered split IDs.
        incumbent = run(
            ("fit", "incumbent"),
            _unique(*(prior(s, a, d) for s, a in train for d in (96, 384))),
        )
        fits = _unique(*(run(("fit", name), fitting) for name in v3.MODELS))
        dev = _unique(
            *(
                run(("validate", s, a), _unique(fits, incumbent, late_labels[s, a]))
                for s, a in validation
            )
        )
        controls = _unique(*(run(("controlled", a), fits) for a in v3.controlled.ARMS))
        split_audit = [
            original_jobs[k] for k in v3.data.prior.STUDY_CASES if k in original_jobs
        ]
        lock = run(("lock",), _unique(dev, controls, split_audit))
    else:
        lock = run(("fit", "monotone_surrogate"), fitting)
    fields = {}
    for seed, arm in validation:
        fields["validation", seed, arm, v3.data.LATE, 8] = late_labels[seed, arm]
    for seed in v3.data.SPLITS["blind"]:
        for arm in v3.data.ARMS:
            fields["primary", seed, arm, v3.data.LATE, 8] = _unique(
                prior(seed, arm, 384), prior(seed, arm, 1536)
            )
    if not late_only:
        for seed in v3.data.HISTORY_SEEDS:
            # V3 generates the registered IC and source histories directly from
            # its pinned runtime. Their only setup input is the manifest above.
            native = {
                sc: run(("native", seed, sc), [])
                for sc in ("fid_flat", "fid_falling", "fid_rising")
            }
            for arm in v3.data.ARMS:
                sources = _unique(native["fid_flat"], native[f"fid_{arm}"])
                for z in v3.data.EPOCHS:
                    jobs = _unique(
                        *(
                            run(("transport", seed, z, arm, q), sources)
                            for q in (384, 1536)
                        )
                    )
                    fields["history", seed, arm, z, 8] = jobs or sources
    return training, lock, fields


def _path_exists(study, root, arm, period, order):
    # The pinned scorer reads the old archive first when both labels exist.
    if (
        period == 8
        and order == 1536
        and original._complete(study, f"seed107097_z6.5_{arm}_path8_d1536")
    ):
        return True
    folder = paths.path.case_dir(root, "historical", arm, period, order)
    checkpoint = folder / "checkpoint.npz"
    if (folder / "result.json").is_file():
        row = paths.path.receipt.read_result(folder / "result.json")
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        if not paths._focal_identity(row["identity"], arm, period, order):
            raise ValueError(f"Wrong or incomplete reference at {folder}")
        return True
    # Legacy paths sometimes have a complete checkpoint without a separate
    # result receipt. Read only its small signed state in the submission process.
    if checkpoint.is_file():
        with np.load(checkpoint, allow_pickle=False) as a:
            state = json.loads(str(a["state"]))
        seal = state.pop("checksum")
        if (
            paths.path.teacher._checksum(state) != seal
            or not paths._focal_identity(state["identity"], arm, period, order)
            or not 0 <= state["completed"] <= paths.path.DOSES
        ):
            raise ValueError(f"Wrong or incomplete dose metadata at {checkpoint}")
        if state["completed"] == paths.path.DOSES:
            return True
    return False


def _plan_paths(repo, study, fine, coarse, previous, original_jobs, queue):
    with successor._lock(fine, "submit"):
        archive = fine / "campaign.json"
        fine_revision = (
            successor._read(archive)["commit"] if archive.exists() else previous.name
        )
        successor._pin(
            archive,
            {
                "commit": fine_revision,
                "study": str(study),
                "seed": 107097,
                "redshift": paths.path.Z,
                "periods": list(paths.path.PERIODS),
                "directions": paths.path.ORDER,
                "doses": paths.path.DOSES,
            },
        )

    def launch(case, parents):
        arm, period, order, root = case
        revision = fine_revision if order == 1536 else previous.name
        env = {
            "PC_PATH_ACTION": "single",
            "PC_PATH_REVISION": revision,
            "PC_PATH_OUTPUT": str(root),
            "PC_PATH_STUDY": str(study),
            "PC_PATH_ARM": arm,
            "PC_PATH_PERIODS": str(period),
            "PC_PATH_DIRECTIONS": str(order),
        }
        name = f"{arm}_{period}"
        if order == 384:
            return successor._launch(
                repo,
                revision,
                root,
                name + "_d384",
                paths.WORKER,
                env,
                parents,
                check_dependencies=True,
            )
        return successor._launch(
            repo,
            revision,
            root,
            name,
            paths.WORKER,
            env,
            parents,
            check_dependencies=True,
            registry="jobs",
            lock_name="submit",
        )

    fields = {}
    for arm in v3.data.ARMS:
        # Every rising morphology score also reads the original focus geometry.
        focus = original_jobs.get(original.FOCUS_CASE) if arm == "rising" else None
        for period in paths.path.PERIODS:
            deps = [focus] if focus else []
            for order, root in ((1536, fine), (384, coarse)):
                if period == 8 and (order == 384 or arm == "rising"):
                    # The 384 field is archived. The original study provides the
                    # rising 1536 field and the 48-cell island used in this score.
                    continue
                if not _path_exists(study, root, arm, period, order):
                    case = (arm, period, order, root)
                    # Native inputs for these path workers are in the validated angular archive.
                    deps.extend(
                        queue.submit(lambda wait, case=case: launch(case, wait), [])
                    )
            fields["historical", 107097, arm, v3.data.LATE, period] = _unique(deps)
    return fields


def prepare_front(output: Path) -> None:
    """Bind the former front worker's archive to the actual signed parent selection."""
    cfg = distilled.data.read_result(output / "reference_plan.json")
    study, work, previous = (Path(cfg[k]) for k in ("study", "work", "previous"))
    _, parent = successor._parent(study, work.parent, work)
    spec = {k: cfg[k] for k in ("study", "work", "fine", "coarse")}
    spec.update(revision=previous.name, parent=parent["bundle_sha256"])
    with successor._lock(previous, "submit"):
        successor._pin(previous / "campaign.json", spec)


def schedule_references(
    repo: Path,
    study: Path,
    angular: Path,
    runtime: Path,
    previous: Path,
    work: Path,
    fine: Path,
    coarse: Path,
    output: Path,
    revision: str,
    lanes: int | None = None,
    *,
    late_only: bool = False,
    labels_only: bool = False,
    training_ready: bool = False,
    training_only: bool = False,
) -> ReferenceJobs:
    """Submit missing physical references and front fit, returning the outstanding PBS tails."""
    if lanes is None and os.getenv("PC_SPATIAL_REFERENCE_LANES"):
        lanes = int(os.environ["PC_SPATIAL_REFERENCE_LANES"])
    if (
        work.name != distilled.PARENT
        or previous.name != distilled.REFERENCE
        or ((training_ready or training_only) and not labels_only)
        or (lanes is not None and lanes < 1)
    ):
        raise ValueError("Invalid pinned reference revision or number of PBS lanes")
    _check_v3_archives(
        work, late_only, training_ready=training_ready, training_only=training_only
    )
    queue = _ReferenceQueue(lanes)
    spec = {
        k: str(p)
        for k, p in (
            ("study", study),
            ("work", work),
            ("fine", fine),
            ("coarse", coarse),
            ("previous", previous),
        )
    }
    manifest = previous / "campaign.json"
    if manifest.is_file():
        cfg = successor._read(manifest)
        if cfg.get("revision") != previous.name or any(
            cfg.get(k) != spec[k] for k in ("study", "work", "fine", "coarse")
        ):
            raise ValueError(f"Reference paths differ from {manifest}")
    with successor._lock(output, "reference_plan"):
        successor._pin(output / "reference_plan.json", distilled.data.signed(spec))
    # Do not acquire independent labels before the graph passes selection.
    # The original 384-direction producer also publishes the matched native
    # input. Launch it only for training cases missing that input.
    if training_only:
        requested = set()
        if not training_ready:
            for seed in v3.data.SPLITS["train"]:
                for arm in v3.data.ARMS:
                    folder = (
                        study
                        / "prospective"
                        / "native"
                        / f"fid_{arm}"
                        / f"seed{seed}"
                        / f"z{v3.data.LATE:g}"
                    )
                    if not original._matched_archive_exists(folder):
                        requested.add(v3.data.prior.prospective_name(seed, arm, 384))
        original_jobs = original.schedule_original_cases(
            repo, study, angular, runtime, requested=requested
        )
        if training_ready:
            return ReferenceJobs([], [], [], {}, {})
    else:
        original_jobs = original.schedule_original_cases(repo, study, angular, runtime)
    training, fit_deps, fields = _plan_v3(
        repo,
        study,
        work,
        original_jobs,
        queue,
        late_only,
        labels_only=labels_only,
        training_ready=training_ready,
        training_only=training_only,
    )
    if training_only:
        return ReferenceJobs(_unique(*training.values()), [], [], {}, training)
    if not labels_only and not manifest.exists():
        prep = successor._launch(
            repo,
            revision,
            output,
            "reference_manifest",
            distilled.WORKER,
            {
                "PC_DISTILLED_RUNTIME": str(runtime),
                "PC_DISTILLED_TASK": "reference_manifest",
                "PC_DISTILLED_REVISION": revision,
                "PC_DISTILLED_OUTPUT": str(output),
            },
            fit_deps,
            check_dependencies=True,
            resources="ncpus=1,mem=4GB,jobfs=1GB,walltime=00:30:00",
        )
        fit_deps = [prep]
    if not labels_only and not (previous / "front.json").is_file():
        fit = successor._launch(
            repo,
            previous.name,
            previous,
            "fit",
            successor.WORKER,
            {
                "PC_SUCC_OUTPUT": str(previous),
                "PC_SUCC_REVISION": previous.name,
                "PC_SUCC_TASK": "fit",
                "PC_SUCC_RUNTIME": str(runtime),
            },
            _unique(fit_deps, *training.values()),
            check_dependencies=True,
        )
        fit_deps = [fit]
    if not late_only:
        fields.update(
            _plan_paths(repo, study, fine, coarse, previous, original_jobs, queue)
        )
    return ReferenceJobs(
        _unique(*training.values()),
        _unique(fit_deps, *fields.values()),
        fit_deps,
        fields,
        training,
    )
