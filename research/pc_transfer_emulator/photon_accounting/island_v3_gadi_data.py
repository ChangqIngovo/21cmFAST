"""Matched native fields and independent 8L angular targets for the L256 campaign."""

import fcntl
import json

import numpy as np

from research.pc_native_rt.workflow import _runtime_identity
from research.pc_transfer_emulator.budget_match import native
from research.pc_transfer_emulator.budget_match.score import _load
from research.pc_transfer_emulator.fesc_validation.native import (
    GEOMETRY,
    escape_parameters,
)
from research.pc_transfer_emulator.fesc_validation.protocol import SCENARIOS, redshifts
from research.pc_transfer_emulator.native_replay import replay as stock
from research.pc_transfer_emulator.validated.run import write

from . import final_teacher_check as teacher
from . import island_prospective as prior
from .pretraining_audit import SPLITS

HISTORY_SEEDS = (172936541, 314159211)
ARMS = teacher.SLOPES
LATE = 6.5
ANCHORS = (20.0, 9.0, 7.0, LATE, 5.0, 3.0)
TRAINING_DOSES = (24, 28, 30, 31)
DEVELOPMENT = (*SPLITS["train"], *SPLITS["validation"])
EPOCHS = tuple(redshifts())


def reference_case(seed, z, arm, order):
    """Name a folded transport for one independent native coeval."""
    return f"seed{seed}_z{z:g}_{arm}_d{order}"


def signed(data):
    """Seal result metadata using the established campaign checksum."""
    return {**data, "checksum": teacher._checksum(data)}


def read_result(path):
    """Read and authenticate a completed artifact."""
    data = json.loads(path.read_text())
    seal = data.pop("checksum")
    if seal != teacher._checksum(data):
        raise ValueError(f"Changed V3 study result at {path}")
    return data


def native_series(work, seed, scenario, *, training_epochs=()):
    """Retain every requested epoch for a new untouched initial condition."""
    epochs = tuple(training_epochs) or EPOCHS
    allowed = SPLITS["train"] if training_epochs else HISTORY_SEEDS
    if (
        not set(epochs) <= set(EPOCHS)
        or seed not in allowed
        or scenario
        not in (
            "fid_flat",
            "fid_falling",
            "fid_rising",
        )
    ):
        raise ValueError("Unregistered history seed or scenario")
    folder = work / "original" / str(seed) / scenario
    folder.mkdir(parents=True, exist_ok=True)
    params = escape_parameters(**SCENARIOS[scenario])
    with (folder / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stock.replay(
            seed,
            GEOMETRY["dimension"],
            GEOMETRY["highres_dimension"],
            GEOMETRY["box_len"],
            list(epochs),
            folder,
            astro_overrides=params,
        )
        record = json.loads((folder / "native_run.json").read_text())
        identity = {
            "seed": seed,
            "geometry": GEOMETRY,
            "native_template_sha256": stock.TEMPLATE_SHA,
            "native_runtime": _runtime_identity(),
            "astro_overrides": params,
        }
        if record["identity"] != identity:
            raise ValueError(
                "New history has different initial-condition or native settings"
            )
        for z in epochs:
            native._coeval(folder, record, z)
        write(
            folder / "ready.json",
            signed(
                {
                    "seed": seed,
                    "scenario": scenario,
                    "epochs": list(epochs),
                    "ic": record["initial_density_sha256"],
                }
            ),
        )


def inputs(study, work, seed, z, arm, *, training_epochs=()):
    """Load the old verified late native field or prepare the matched history coeval."""
    if arm not in ARMS or z not in EPOCHS:
        raise ValueError("Unregistered slope or epoch")
    if not training_epochs and (seed in DEVELOPMENT or seed in SPLITS["blind"]):
        if z != LATE:
            raise ValueError("The old prospective archive holds only z=6.5")
        name = prior.prospective_name(seed, arm, 384)
        fields, identity = prior._inputs(study, name)
        return fields, identity["archive_sha256"], identity["ic_sha256"]
    epochs = tuple(training_epochs) or EPOCHS
    allowed = SPLITS["train"] if training_epochs else HISTORY_SEEDS
    if seed not in allowed or z not in epochs:
        raise ValueError("Unregistered history seed")
    scenario = f"fid_{arm}"
    records = {}
    for sc in ("fid_flat", scenario):
        folder = work / "original" / str(seed) / sc
        ready = read_result(folder / "ready.json")
        series = json.loads((folder / "native_run.json").read_text())
        if (
            ready["epochs"] != list(epochs)
            or ready["ic"] != series["initial_density_sha256"]
        ):
            raise ValueError("Incomplete native time series")
        records[sc] = folder, series
    if (
        records["fid_flat"][1]["initial_density_sha256"]
        != records[scenario][1]["initial_density_sha256"]
    ):
        raise ValueError("Mismatch between ICs for target budget and slope")
    yield0 = json.loads(stock.TEMPLATE.read_text())["astro_params"]["POP2_ION"]
    matched = work / "matched_history"
    record = native._match_epoch(matched, scenario, seed, z, records, yield0)
    folder = matched / "native" / scenario / f"seed{seed}" / f"z{z:g}"
    receipt = json.loads((folder / "stock_receipt.json").read_text())
    return (
        _load(folder / "native.npz", receipt),
        record["archive_sha256"],
        record["initial_density_sha256"],
    )


def transport(
    study,
    work,
    seed,
    z,
    arm,
    order,
    threads,
    *,
    training_epochs=(),
    retain_training_doses=TRAINING_DOSES,
):
    """Compute an 8L, 32-dose reference, resuming its per-dose checkpoints."""
    case = reference_case(seed, z, arm, order)
    fields, stamp, ic = (
        inputs(study, work, seed, z, arm, training_epochs=training_epochs)
        if training_epochs
        else inputs(study, work, seed, z, arm)
    )
    s, c = fields["s"], fields["c"]
    dest = work / case
    dest.mkdir(parents=True, exist_ok=True)
    ident = {
        "commit": work.name,
        "case": case,
        "seed": seed,
        "z": z,
        "arm": arm,
        "native_sha256": stamp,
        "initial_density_sha256": ic,
        "settings": [8, order, 32],
        "kernel": teacher.solver.build_identity(source_cube_periods=8),
    }
    with (dest / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = dest / "result.json"
        if result.exists():
            if read_result(result)["identity"] != ident:
                raise ValueError(f"Prior reference has different provenance at {dest}")
            return
        if np.all(s == 0):
            x = np.ones_like(c)
            method = "exact_zero_emission"
            escaped, pending, residual = 0.0, 0.0, 0.0
        else:
            x, info = teacher._solve_doses(
                s,
                c,
                z,
                GEOMETRY["box_len"],
                (8, order, 32),
                threads,
                dest,
                ident,
                folded=True,
                retain_doses=retain_training_doses
                if z == LATE and seed in SPLITS["train"] and order == 1536
                else (),
            )
            with np.load(dest / "checkpoint.npz", allow_pickle=False) as cp:
                state = json.loads(str(cp["state"]))
            escaped, pending = state["escaped"], state["pending"]
            residual = info["relative_photon_residual"]
            method = "folded_transport"
        write(
            result,
            signed(
                {
                    "identity": ident,
                    "method": method,
                    "field_sha256": teacher._digest(x),
                    "escaped": escaped,
                    "pending": pending,
                    "relative_photon_residual": residual,
                }
            ),
        )


def reference(study, work, seed, z, arm, order, fields, native_sha, ic):
    """Read continuous teacher labels and the independent escaped-plus-pending count."""
    if (seed in DEVELOPMENT and order == 384) or seed in SPLITS["blind"]:
        if z != LATE:
            raise ValueError("Historical teacher is a single coeval")
        case = prior.prospective_name(seed, arm, order)
        row = prior.read_prospective(study, case)
        _, x = prior.load_prospective(study, case)
        if (
            row["identity"]["archive_sha256"] != native_sha
            or row["identity"]["ic_sha256"] != ic
        ):
            raise ValueError("Old angular label belongs to different inputs")
        with np.load(study / case / "checkpoint.npz", allow_pickle=False) as cp:
            state = json.loads(str(cp["state"]))
        return x, state["escaped"] + state["pending"]
    case = reference_case(seed, z, arm, order)
    folder = work / case
    row = read_result(folder / "result.json")
    ident = row["identity"]
    if (
        ident["native_sha256"],
        ident["initial_density_sha256"],
        ident["commit"],
        ident["case"],
        ident["settings"],
    ) != (native_sha, ic, work.name, case, [8, order, 32]):
        raise ValueError("New angular label belongs to different inputs or settings")
    c, s = fields["c"], fields["s"]
    if row["method"] == "exact_zero_emission" and np.all(s == 0):
        x = np.ones_like(c)
    elif row["method"] == "folded_transport":
        with np.load(folder / "checkpoint.npz", allow_pickle=False) as cp:
            state, ions = json.loads(str(cp["state"])), cp["ions"]
        seal = state.pop("checksum")
        if (
            seal != teacher._checksum(state)
            or state["identity"] != ident
            or state["completed"] != 32
            or state["ions_sha256"] != teacher._digest(ions)
            or (state["escaped"], state["pending"]) != (row["escaped"], row["pending"])
        ):
            raise ValueError("Incomplete or inconsistent angular checkpoint")
        if (
            ions.shape != c.shape
            or not np.isfinite(ions).all()
            or np.any(ions < 0)
            or np.any(ions > c)
        ):
            raise ValueError("Ionized count outside the physical range")
        x = 1.0 - ions / c
    else:
        raise ValueError("Unknown angular reference type")
    reserve = row["escaped"] + row["pending"]
    e = s.sum(dtype=np.longdouble)
    absorbed = np.sum((1.0 - x) * c, dtype=np.longdouble)
    if (
        teacher._digest(x) != row["field_sha256"]
        or not np.isfinite(reserve)
        or reserve < 0
        or abs(e - absorbed - reserve) > 1.0e-9 * (e if e else 1.0)
    ):
        raise ValueError(
            "Independent angular field or photon ledger failed verification"
        )
    return x, reserve


def training_prefixes(
    work,
    seed,
    arm,
    source,
    capacity,
    native_sha,
    ic,
    *,
    available_only=False,
    doses=TRAINING_DOSES,
):
    """Load verified intermediate teacher exposures for this training realization only."""
    if seed not in SPLITS["train"] or arm not in ARMS:
        raise ValueError("Dose histories are restricted to training seeds")
    case = reference_case(seed, LATE, arm, 1536)
    folder = work / case
    row = read_result(folder / "result.json")
    ident = row["identity"]
    expected = {
        "commit": work.name,
        "case": case,
        "seed": seed,
        "z": LATE,
        "arm": arm,
        "native_sha256": native_sha,
        "initial_density_sha256": ic,
        "settings": [8, 1536, 32],
    }
    if any(ident[k] != v for k, v in expected.items()):
        raise ValueError("Training exposure belongs to different native inputs")
    if row["method"] == "exact_zero_emission" and not source.any():
        return []
    samples = []
    emitted = np.sum(source, dtype=np.longdouble)
    atoms = np.sum(capacity, dtype=np.longdouble)
    for dose in doses:
        path = folder / "prefix" / f"dose{dose:02d}.npz"
        if available_only and not path.exists():
            continue
        with np.load(path, allow_pickle=False) as cp:
            state, ions = json.loads(str(cp["state"])), cp["ions"]
        seal = state.pop("checksum")
        escaped, pending = state["escaped"], state["pending"]
        q = emitted * (dose / 32)
        if (
            seal != teacher._checksum(state)
            or state["identity"] != ident
            or state["completed"] != dose
            or ions.dtype != np.float64
            or ions.shape != capacity.shape
            or state["ions_sha256"] != teacher._digest(ions)
            or not np.isfinite(ions).all()
            or np.any(ions < 0)
            or np.any(ions > capacity)
            or not np.isfinite([escaped, pending]).all()
            or min(escaped, pending) < 0
            or abs(q - ions.sum(dtype=np.longdouble) - escaped - pending)
            > 2e-10 * (q if q else 1.0)
        ):
            raise ValueError(f"Invalid signed prefix or photon ledger at {path}")
        samples.append(
            (dose, 1.0 - ions / capacity, float((escaped + pending) / atoms))
        )
    return samples
