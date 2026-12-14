"""Physical L256 coevals and independent native labels for the bridge audit.

Only inputs() supplies model inputs. It drops the stock ES field and never
opens a finite-transport label. The two escape laws are evaluated at the
same IC and fid_flat photon budget separately at each coeval.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

from research.pc_transfer_emulator.fesc_validation.protocol import (
    SCENARIOS,
    SEEDS,
    redshifts,
)

if TYPE_CHECKING:
    import numpy as np

ARMS = ("falling", "rising")
EPOCHS = tuple(redshifts())
# Keep the submission preflight independent of the compute Python environment.
# Tests compare these pins to the original campaign modules.
_ANGULAR = "c11b5bfc4d17b0123763996bdc88bfeb7cf508af"
_SCAN = "f0d7b7c60f105f5b69eff3837e5d809e14dba3cf"
_ORIGINAL = "66d64f04140e27af5df86b3fb7f37f3ccf2b6fe4"
_MATCHED = "b70792acd5ead0abdaa6f5755f3a38a511cac677"
_STUDY = "d0d7e7e20048d930fa3f62317985039fce2821d8"
_HISTORY = "7b3a1233e1df070a58307b20e15219085f856b4d"
_SUCCESSOR = "b18004fcb766cd8507c2e463616b3c2ba0333f3f"
_DIGESTS = ("archive_sha256", "target_archive_sha256", "ic_sha256", "arrays")


def _folder(matched: str | Path, seed: int, z: float, arm: str) -> Path:
    if seed not in SEEDS or z not in EPOCHS or arm not in ARMS:
        raise ValueError("Unregistered physical L256 coeval")
    return Path(matched) / "native" / f"fid_{arm}" / f"seed{seed}" / f"z{z:g}"


def _fine_root(runs: Path, study: Path) -> Path:
    """Follow only the existing pinned successor's pointer to its fine controls."""
    root = runs / "pc_teacher_path_audit_L256"
    pointer = runs / "pc_island_front_L256" / _HISTORY / _SUCCESSOR / "campaign.json"
    if not pointer.is_file():
        return root / _SUCCESSOR
    record = json.loads(pointer.read_text())
    fine = Path(record["fine"]).resolve()
    if (
        record["revision"] != _SUCCESSOR
        or Path(record["work"]).name != _HISTORY
        or Path(record["study"]).resolve() != study
        or fine.parent != root.resolve()
    ):
        raise ValueError(f"Unrelated fine path campaign at {pointer}")
    return fine


def design(runs: Path) -> dict:
    """Resolve the frozen archives using only manifests and file metadata."""
    runs = Path(runs).resolve()
    base = runs / "pc_angular_checks_L256_v1" / _ANGULAR
    angular = json.loads((base / "campaign.json").read_text())
    parent, matched, scan = (
        Path(angular[key]).resolve() for key in ("parent", "matched", "scan")
    )
    path = json.loads((scan / "campaign.json").read_text())
    original = Path(path["base"]).resolve()
    report = json.loads((matched / "reports" / "summary.json").read_text())
    if (
        angular["commit"] != _ANGULAR
        or (angular["scan_commit"], path["commit"], scan.name) != (_SCAN,) * 3
        or (path["archive_commit"], original.name) != (_ORIGINAL,) * 2
        or Path(path["matched"]).resolve() != matched
        or Path(path["parent"]).resolve() != parent
        or (report["commit"], matched.name) != (_MATCHED,) * 2
        or not report["complete"]
        or report["seeds"] != list(SEEDS)
        or report["redshifts"] != list(EPOCHS)
        or report["paired_epochs"] != len(SEEDS) * len(EPOCHS)
    ):
        raise ValueError("Incompatible L256 matched, path or angular archive")
    for name in (
        "runtime.env",
        "python_path.txt",
        "native_source_path.txt",
        "compiler_path.txt",
    ):
        if not (parent / name).is_file():
            raise FileNotFoundError(parent / name)
    for seed in SEEDS:
        for z in EPOCHS:
            for arm in ARMS:
                folder = _folder(matched, seed, z, arm)
                for name in ("native.npz", "match.json", "stock_receipt.json"):
                    if not (folder / name).is_file():
                        raise FileNotFoundError(folder / name)
    study = runs / "pc_island_study_L256_v1" / _STUDY
    return {
        "parent": str(parent),
        "matched": str(matched),
        "base": str(base),
        "scan": str(scan),
        "original": str(original),
        "study": str(study),
        "fine": str(_fine_root(runs, study)),
    }


def _load_inputs(plan: dict, seed: int, z: float, arm: str) -> tuple[dict, dict]:
    from . import final_teacher_check as teacher

    folder = _folder(plan["matched"], seed, z, arm)
    match = teacher.native.read_match(folder)
    receipt = json.loads((folder / "stock_receipt.json").read_text())
    anchor = teacher._anchor(seed, z, arm)
    if (
        (match["seed"], match["z"], match["scenario"]) != (seed, z, f"fid_{arm}")
        or match["archive_sha256"] != anchor["native_sha256"]
        or receipt["array_sha256"]["s"] != anchor["source_sha256"]
    ):
        raise ValueError(f"Native source differs from the frozen campaign at {folder}")
    fields = teacher._load(folder / "native.npz", receipt)
    metadata = {
        "seed": seed,
        "z": z,
        "arm": arm,
        "ic_sha256": match["initial_density_sha256"],
        "archive_sha256": match["archive_sha256"],
        "target_archive_sha256": match["target_archive_sha256"],
        "arrays": receipt["array_sha256"],
        "budget_target_mean": match["budget_target_mean"],
        "budget_matched_mean": match["budget_matched_mean"],
        "yield_factor": match["yield_factor"],
        **SCENARIOS[f"fid_{arm}"],
    }
    return fields, metadata


def inputs(
    plan: dict, seed: int, z: float, arm: str
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Authenticate s and c against the archived 21cmFAST inputs and Gadi audit."""
    fields, metadata = _load_inputs(plan, seed, z, arm)
    return fields["s"], fields["c"], metadata


def stock_es(plan: dict, metadata: dict) -> np.ndarray:
    """Load stock ES xHI for an independent comparison after prediction."""
    fields, current = _load_inputs(
        plan, metadata["seed"], metadata["z"], metadata["arm"]
    )
    if current != metadata:
        raise ValueError("Stock ES does not belong to the forecast inputs")
    return fields["x"]


def check_pair(falling: dict, rising: dict) -> None:
    """Check joint initial conditions, density and photon budget before differencing."""
    from research.pc_transfer_emulator.budget_match.native import BUDGET_RTOL

    keys = ("seed", "z", "ic_sha256", "target_archive_sha256", "budget_target_mean")
    if (
        (falling["arm"], rising["arm"]) != ARMS
        or any(falling[k] != rising[k] for k in keys)
        or falling["arrays"]["c"] != rising["arrays"]["c"]
        or not math.isclose(
            falling["budget_matched_mean"],
            rising["budget_matched_mean"],
            rel_tol=BUDGET_RTOL,
        )
    ):
        raise ValueError("Unmatched rising and falling physical coevals")


def _archived(
    plan: dict, seed: int, z: float, arm: str, settings: tuple[int, int, int]
) -> tuple[Path, str, bool] | None:
    """Locate the original label only when all transport settings coincide."""
    from . import final_teacher_check as teacher
    from . import path_scan

    if z not in teacher.EPOCHS:
        return None
    periods, order, doses = settings
    prefix = f"seed{seed}_z{z:g}_{arm}_"
    for variant, historical in teacher.SETTINGS.items():
        if settings == historical:
            return Path(plan["original"]) / (prefix + variant), variant, False
    if doses != 32:
        return None
    if periods in path_scan.PERIODS[2:] and order == 96:
        variant = f"path{periods}"
        return Path(plan["scan"]) / (prefix + variant), variant, True
    if z == 6.5 and periods == 8 and order in (384, 1536):
        variant = f"path8_d{order}"
        folder = Path(plan["base" if order == 384 else "study"]) / (prefix + variant)
        if order == 384 or (folder / "result.json").is_file():
            return folder, variant, True
    return None


def _check_inputs(
    seed: int, z: float, arm: str, s: np.ndarray, c: np.ndarray, metadata: dict
) -> None:
    from . import final_teacher_check as teacher

    if (
        (metadata["seed"], metadata["z"], metadata["arm"]) != (seed, z, arm)
        or teacher._digest(s) != metadata["arrays"]["s"]
        or teacher._digest(c) != metadata["arrays"]["c"]
    ):
        raise ValueError("Changed source or capacity at reference evaluation")


def reference(
    work: Path,
    plan: dict,
    seed: int,
    z: float,
    arm: str,
    order: int,
    s: np.ndarray,
    c: np.ndarray,
    metadata: dict,
    threads: int,
    *,
    periods: int = 8,
    doses: int = 32,
    cached_only: bool = False,
) -> tuple[np.ndarray, float, dict]:
    """Return native xHI, absolute escaped plus pending photons, and provenance.

    Use the archived teacher's per-case lock and per-dose restart. Keep new
    receipts under the validation revision, separate from all old archives.
    A cache-only reader never invokes the solver or compiles the kernel.
    """
    import numpy as np

    from . import final_teacher_check as teacher
    from .angular_checkpoint import _neutral
    from .path_scan_report import _packed_core

    matched = Path(plan["matched"])
    _folder(matched, seed, z, arm)
    settings = (periods, order, doses)
    if (
        any(type(i) is not int or i < 1 for i in (*settings, threads))
        or order not in (96, 384, 1536)
        or doses & (doses - 1)
    ):
        raise ValueError("Invalid native transport configuration")
    _check_inputs(seed, z, arm, s, c, metadata)
    saved = _archived(plan, seed, z, arm, settings)
    if saved is not None and (saved[0] / "result.json").is_file():
        folder, variant, folded = saved
    else:
        # Missing historical results may be regenerated only in the new
        # validation directory. A published receipt must always verify.
        saved = None
        variant = f"path{periods}_d{order}_n{doses}"
        # _run_settings stamps its output directory's basename as the git SHA.
        folder = (
            work / "native_reference" / work.name / f"seed{seed}_z{z:g}_{arm}_{variant}"
        )
        folded = True
    receipt = folder / "result.json"
    cached = receipt.is_file()
    if not cached:
        if saved is not None or cached_only:
            raise FileNotFoundError(receipt)
        stop = os.environ.get("PC_VALIDATION_STOP")
        teacher._run_settings(
            folder.parent,
            matched,
            folder.name,
            threads,
            seed,
            z,
            arm,
            variant,
            settings,
            folded=True,
            deadline=float(stop) if stop else None,
        )
    row = teacher._read(receipt)
    identity = row["identity"]
    expected = {
        "case": folder.name,
        "commit": folder.parent.name,
        "seed": seed,
        "z": z,
        "slope": arm,
        "settings": list(settings),
        "variant": variant,
        **{key: metadata[key] for key in _DIGESTS},
    }
    if any(identity[k] != v for k, v in expected.items()) or (
        folded and identity.get("periodic_storage") != "fundamental_box"
    ):
        raise ValueError(
            f"Reference identity differs from the requested case at {folder}"
        )
    _packed_core(folder, row)
    atoms = float(c.sum(dtype=np.longdouble))
    emitted = float(s.sum(dtype=np.longdouble))
    x = _neutral(folder, row, c, atoms, emitted)
    # Preserve absolute counts from the signed checkpoint, even at tiny reserve.
    with np.load(folder / "checkpoint.npz", allow_pickle=False) as cp:
        state = json.loads(str(cp["state"]))
    if (
        state.pop("checksum", None) != teacher._checksum(state)
        or state["identity"] != identity
    ):
        raise ValueError(f"Changed native checkpoint at {folder}")
    escaped, pending = state["escaped"], state["pending"]
    reserve = escaped + pending
    audit = {
        "path": str(folder),
        "method": "archived_native" if saved else "folded_native",
        "cached": cached,
        "settings": list(settings),
        "kernel": identity["kernel"],
        "field_sha256": teacher._digest(x),
        "escaped": escaped,
        "pending": pending,
        "reserve_per_H": reserve / atoms,
        "relative_photon_residual": row["relative_photon_residual"],
    }
    return x, reserve, audit


def fine_anchor(
    plan: dict,
    seed: int,
    z: float,
    arm: str,
    s: np.ndarray,
    c: np.ndarray,
    metadata: dict,
) -> tuple[np.ndarray, float, dict] | None:
    """Read an existing historical 1536-direction control or return None.

    The original campaign used the angular receipt format. The successor
    also archived path-audit checkpoints for 107097. These use direct source
    and capacity hashes and omit the packed core. Both paths are read-only.
    """
    import numpy as np

    from . import final_teacher_check as teacher
    from . import island_teacher_path_audit as path

    if z != 6.5:
        return None
    _folder(plan["matched"], seed, z, arm)
    study = Path(plan["study"])
    if _archived(plan, seed, z, arm, (8, 1536, 32)) is not None:
        return reference(
            study, plan, seed, z, arm, 1536, s, c, metadata, 1, cached_only=True
        )
    if seed != 107097 or "fine" not in plan:
        return None
    root = Path(plan["fine"])
    folder = path.case_dir(root, "historical", arm, 8, 1536)
    receipt = folder / "result.json"
    if not receipt.is_file():
        return None
    _check_inputs(seed, z, arm, s, c, metadata)
    manifest = json.loads((root / "campaign.json").read_text())
    if manifest != {
        "commit": root.name,
        "study": str(study),
        "seed": seed,
        "redshift": z,
        "periods": list(path.PERIODS),
        "directions": 1536,
        "doses": 32,
    }:
        raise ValueError(f"Incompatible path-audit campaign at {root}")
    # Bind to the original 384 kernel source without compiling on cache hits.
    base, _, _ = _archived(plan, seed, z, arm, (8, 384, 32))
    baseline = teacher._read(base / "result.json")["identity"]
    row = teacher._read(receipt)
    kernel = row["identity"]["kernel"]
    if (
        any(baseline[k] != metadata[k] for k in _DIGESTS)
        or baseline["kernel"]["source_sha256"] != kernel["source_sha256"]
    ):
        raise ValueError(f"Historical kernel or native inputs differ at {folder}")
    identity = {
        "experiment": "domain_length",
        "cohort": "historical",
        "seed": seed,
        "arm": arm,
        "z": z,
        "box": 256.0,
        "periods": 8,
        "directions": 1536,
        "doses": 32,
        "s": metadata["arrays"]["s"],
        "c": metadata["arrays"]["c"],
        "kernel": kernel,
    }
    x, inventory = path._state(folder / "checkpoint.npz", s, c, identity)
    digest = teacher._digest(x)
    if row != {"identity": identity, "field_sha256": digest, **inventory}:
        raise ValueError(f"Fine receipt and checkpoint disagree at {folder}")
    reserve = inventory["escaped"] + inventory["pending"]
    emitted = s.sum(dtype=np.longdouble)
    absorbed = np.sum((1 - x) * c, dtype=np.longdouble)
    audit = {
        "path": str(folder),
        "method": "archived_native_path",
        "cached": True,
        "settings": [8, 1536, 32],
        "kernel": kernel,
        "field_sha256": digest,
        "reserve_per_H": float(reserve / c.sum(dtype=np.longdouble)),
        "relative_photon_residual": float(abs(emitted - absorbed - reserve) / emitted),
        **inventory,
    }
    return x, reserve, audit
