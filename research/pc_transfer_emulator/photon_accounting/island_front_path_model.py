"""Load or fit a separately identified front correction to the locked monotone spatial readout."""

import argparse
import hashlib
import json
from pathlib import Path

from . import island_front_residual as front
from . import island_monotone_surrogate as monotone
from . import island_path_forecast as parent
from . import island_v3_gadi_data as data
from .final_teacher_check import _checksum, _digest
from .pretraining_audit import SPLITS

NAME = "monotone_front_residual"
SCHEMA = "calibrated-front-residual-receipt-v1"
PILOT_FRONT_SHA256 = "28dda336d5b8457ed3beba5e75e49728e0b330db8739617c5a41702aee7238eb"


def _source_sha():
    return hashlib.sha256(Path(front.__file__).read_bytes()).hexdigest()


def attach(bundle, calibration, *, expected_front_sha256=None):
    """Bind a front receipt to its original parent coefficient bundle and runtime."""
    evidence = json.loads(Path(calibration).read_text())
    seal = evidence.pop("sha256", None)
    if (
        seal != _checksum(evidence)
        or evidence.get("schema") != SCHEMA
        or evidence.get("source_sha256") != _source_sha()
        or evidence.get("source_file") != Path(front.__file__).name
        or evidence.get("parent_forecast_sha256") != bundle["bundle_sha256"]
    ):
        raise ValueError("Front calibration checksum, source or parent bundle differs")
    pilot = bundle["parent_schema"] == "island-fluence-v3"
    pilot_replay = pilot and seal != PILOT_FRONT_SHA256
    if expected_front_sha256 is not None and seal != expected_front_sha256:
        raise ValueError("Unexpected front calibration receipt")
    if pilot_replay and (
        expected_front_sha256 is None
        or evidence.get("parent_model_sha256") != bundle["model_sha256"]
    ):
        raise ValueError(
            "A regenerated pilot calibration requires an independent receipt pin and the parent coefficients"
        )
    geometry = evidence["geometry"]
    if (
        geometry["periods"],
        geometry["doses"],
        geometry["reference_directions"],
        geometry["dimension"],
    ) != (8, 32, 1536, bundle["model"]["shape"][0]) or (
        geometry["box_len"],
        geometry["redshift"],
        geometry["cell_cMpc"],
    ) != (
        bundle["model"]["box_len"],
        bundle["model"]["redshift"],
        bundle["model"]["box_len"] / geometry["dimension"],
    ):
        raise ValueError("Incompatible front training geometry")
    overlay = evidence["model"]
    sha = _checksum(overlay)
    if overlay.get("schema") != front.SCHEMA or sha != evidence["model_sha256"]:
        raise ValueError("Unexpected front coefficients")
    parent_sha = bundle["model_sha256"]
    if (
        bundle["parent_schema"] == "island-fluence-v3-gadi"
        and evidence.get("parent_model_sha256") != parent_sha
    ):
        raise ValueError("Front receipt did not fit the requested Gadi candidate")
    revised = {**bundle["model"], "front_calibration": overlay}
    return {
        **bundle,
        "name": NAME,
        "model": revised,
        "model_sha256": _checksum(revised),
        "parent_candidate": bundle["name"],
        "parent_model_sha256": parent_sha,
        "front_calibration_sha256": seal,
        "front_model_sha256": sha,
        "front_training_seeds": overlay["training_seeds"],
        "front_calibration_origin": (
            "regenerated_pilot"
            if pilot_replay
            else "registered_pilot"
            if pilot
            else "gadi_local_fit"
        ),
        "extended_source_sha256": _checksum(
            {
                "path": bundle["extended_source_sha256"],
                "front": _source_sha(),
                "binding": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            }
        ),
    }


def fit_gadi(selection, study, work, output, *, threads=1, candidate=None):
    """Fit only on the four original Gadi training seeds and their two existing 1536 labels."""
    from .island_path_forecast_score import _store

    bundle = parent.load_bundle(selection, candidate=candidate)
    if (
        bundle["parent_schema"] != "island-fluence-v3-gadi"
        or bundle["training_commit"] != Path(work).name
    ):
        raise ValueError("Expected a Gadi selection from this checkpoint directory")
    seeds = sorted(SPLITS["train"])
    if sorted(bundle["model"]["training_seeds"]) != seeds:
        raise ValueError("Parent fit does not have the registered Gadi training seeds")
    cases = [(seed, i) for seed in seeds for i in range(len(data.ARMS))]
    records = []

    def samples():
        for seed, arm_index in cases:
            arm = data.ARMS[arm_index]
            native, sha, ic = data.inputs(study, work, seed, data.LATE, arm)
            s, c = native["s"], native["c"]
            fine, _ = data.reference(
                study, work, seed, data.LATE, arm, 1536, native, sha, ic
            )
            prepared = monotone.prepare(
                bundle["model"],
                s,
                c,
                redshift=data.LATE,
                box_len=256.0,
                threads=threads,
                periods=8,
                retain_front=True,
            )
            if "front_context" not in prepared:
                raise ValueError("Gadi training coeval has no angular exposure history")
            predicted, _ = monotone.from_prepared(prepared)
            hist, ref, upper, per = prepared.pop("front_context")
            records.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "native_archive_sha256": sha,
                    "initial_density_sha256": ic,
                    "source_sha256": _digest(s),
                    "capacity_sha256": _digest(c),
                    "fine_xhi_sha256": _digest(fine),
                }
            )
            yield (seed, arm_index), hist, ref, upper, c, predicted, fine, per

    # The pair identifies the native amplitude and draw used for the fixed
    # per-case voxel subsample. The public receipt retains distinct seed and arm.
    correction = front.fit(samples(), training_seeds=cases)
    correction["training_seeds"] = seeds
    correction["training_cases"] = [
        {"seed": seed, "arm": data.ARMS[i]} for seed, i in cases
    ]
    report = {
        "schema": SCHEMA,
        "model": correction,
        "model_sha256": _checksum(correction),
        "parent_model_sha256": bundle["model_sha256"],
        "parent_forecast_sha256": bundle["bundle_sha256"],
        "parent_fit_sha256": bundle["candidate_fit_sha256"],
        "source_file": Path(front.__file__).name,
        "source_sha256": _source_sha(),
        "training": records,
        "geometry": {
            "box_len": 256.0,
            "cell_cMpc": 2.0,
            "dimension": 128,
            "doses": 32,
            "periods": 8,
            "redshift": data.LATE,
            "reference_directions": 1536,
        },
    }
    _store(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("selection", "study", "work", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--candidate", choices=["monotone_surrogate"])
    fit_gadi(**vars(parser.parse_args()))
