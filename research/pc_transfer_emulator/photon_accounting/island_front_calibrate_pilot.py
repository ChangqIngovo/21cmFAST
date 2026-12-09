"""Reconstruct the single-pass spatial correction using authenticated pilot training coevals."""

import argparse
import hashlib
import json
from pathlib import Path

from . import island_front_path_model as binding
from . import island_front_residual as head
from . import island_monotone_surrogate as monotone
from . import island_multifidelity_data as data
from . import island_path_forecast as parent
from .final_teacher_check import _checksum
from .island_path_forecast_score import _store
from .island_pilot import _draw

HISTORICAL_TRAINING = (91064021, 91064039)


def calibrate(
    parent_path, work, historical, output, *, threads=1, expected_model_sha256=None
):
    """Fit fixed hyperparameters to native inputs and reconstructed 1536-direction labels."""
    if not 1 <= threads <= 32:
        raise ValueError("Expected 1 to 32 CPU threads")
    bundle = parent.load_bundle(
        parent_path,
        candidate="monotone_surrogate",
        expected_model_sha256=expected_model_sha256,
    )
    if bundle["parent_schema"] != "island-fluence-v3" or bundle["model"]["shape"] != [
        16,
        16,
        16,
    ]:
        raise ValueError("Expected an authenticated 16-grid pilot parent forecast")
    seeds = (*data.TRAIN, *HISTORICAL_TRAINING)
    training = []

    def samples():
        for seed in seeds:
            s, c = _draw(seed)
            folder = historical if seed in HISTORICAL_TRAINING else work
            truth, inventory = data._read(folder, seed, 1536, s, c)
            state = monotone.prepare(
                bundle["model"],
                s,
                c,
                box_len=32.0,
                redshift=6.5,
                periods=8,
                phase_mode="parent_phase",
                threads=threads,
                retain_front=True,
            )
            baseline, _ = monotone.from_prepared(state)
            history, index, upper, per_pivot = state["front_context"]
            training.append(
                {
                    "seed": seed,
                    "final_1536_checkpoint_sha256": inventory["checkpoint_sha256"],
                    "source_sha256": inventory["source_sha256"],
                    "capacity_sha256": inventory["capacity_sha256"],
                }
            )
            yield seed, history, index, upper, c, baseline, truth, per_pivot

    model = head.fit(samples(), training_seeds=seeds)
    record = {
        "schema": binding.SCHEMA,
        "mode": "local-pilot-recalibration",
        "geometry": {
            "box_len": 32.0,
            "cell_cMpc": 2.0,
            "dimension": 16,
            "doses": 32,
            "periods": 8,
            "redshift": 6.5,
            "reference_directions": 1536,
        },
        "source_file": Path(head.__file__).name,
        "source_sha256": hashlib.sha256(Path(head.__file__).read_bytes()).hexdigest(),
        "parent_forecast_sha256": bundle["bundle_sha256"],
        "parent_model_sha256": bundle["model_sha256"],
        "training": training,
        "historical_training_seeds": list(HISTORICAL_TRAINING),
        "model": model,
        "model_sha256": _checksum(model),
    }
    _store(output, record)
    return _checksum(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parent", required=True, type=Path, help="locked parent forecast.json"
    )
    parser.add_argument(
        "--work",
        required=True,
        type=Path,
        help="four original training-seed 1536-direction references",
    )
    parser.add_argument(
        "--historical",
        required=True,
        type=Path,
        help="completed prior 1536-direction references for 91064021 and 91064039",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="new local calibration receipt"
    )
    parser.add_argument(
        "--expected-model-sha256",
        help="Independently verified digest of the fit from a local parent replay",
    )
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    checksum = calibrate(
        args.parent,
        args.work,
        args.historical,
        args.output,
        threads=args.threads,
        expected_model_sha256=args.expected_model_sha256,
    )
    print(  # noqa: T201 - emit the independent local receipt pin
        json.dumps({"calibration": str(args.output), "expected_front_sha256": checksum})
    )
