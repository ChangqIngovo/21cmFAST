"""Summarize the frozen N128 experiment, including missing and failed evaluations."""
import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

SPLITS = ("validation", "regression", "blind")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def diagnosed_cases(rows):
    """Evaluate both reported failure cases independently of the split averages."""
    cases = {r["redshift"]: r for r in rows if r["seed"] == 95417}
    if not {6., 6.5}.issubset(cases):
        raise ValueError("Missing seed 95417 regression at z=6 or 6.5")
    structure = cases[6.5]
    comparisons = {}
    for name in ("MAE", "phase_disagreement", "low_k_residual_rms"):
        old, new = (structure[m][name] for m in ("baseline", "candidate"))
        if not all(math.isfinite(v) and v >= 0 for v in (old, new)):
            raise ValueError(f"Invalid paired {name} in the diagnosed regression")
        comparisons[name] = {"baseline": old, "candidate": new,
                             "passed": new <= old if name == "phase_disagreement" else new < old}
    field = structure["candidate"]
    shells = field["bands"]["previous_physical_band"]["shells"]
    errors = [abs(s["signed_error"]) for s in shells if s["signed_error"] is not None]
    if any(not math.isfinite(v) for v in errors):
        raise ValueError("Invalid original-band shell error at z=6.5")
    full_band = len(shells) == 8 and {s["shell"] for s in shells} == set(range(1, 9))
    comparisons["original_active_shells"] = {
        "defined": len(errors), "above_one_percent": sum(v > .01 for v in errors),
        "maximum_relative_error": max(errors, default=None),
        "passed": field["phase"] == "active_or_early" and full_band and len(errors) == 8 and max(errors) <= .01,
    }
    endpoint = {}
    for name in ("baseline", "candidate"):
        m = cases[6.][name]
        matched = (m["teacher_saturated"] is True and m["missed_saturation"] is False
                   and m["false_saturation"] is False and m["prediction_xHI_mass"] == 0.
                   and m["prediction_xHI_volume"] == 0. and m["teacher_xHI_mass"] == 0.
                   and m["teacher_xHI_volume"] == 0.)
        endpoint[name] = {"teacher_saturated": m["teacher_saturated"],
                          "matched_saturated_snapshots": int(matched),
                          "prediction_xHI_mass": m["prediction_xHI_mass"],
                          "prediction_xHI_volume": m["prediction_xHI_volume"]}
    endpoint["required_saturated_snapshots"] = 1
    endpoint["passed"] = endpoint["candidate"]["matched_saturated_snapshots"] == 1
    return {"seed": 95417, "z6p5_structure": comparisons, "z6_endpoint": endpoint,
            "passed": all(v["passed"] for v in comparisons.values()) and endpoint["passed"]}


def summarize(root):
    protocol_path = root / "protocol.json"
    manifest_path = root / "manifest.json"
    model_path = root / "candidate.json"
    protocol, manifest, model = (read(p) for p in (protocol_path, manifest_path, model_path))
    manifest_hash, model_hash = digest(manifest_path), digest(model_path)
    if (manifest["protocol_sha256"] != digest(protocol_path)
            or protocol["dimension"] != 128 or protocol["box_len"] != 256):
        raise ValueError("Report does not describe the frozen L256/N128 experiment")

    results = {}
    for split in SPLITS:
        path = root / "reports" / (split + ".json")
        if not path.exists():
            results[split] = {"status": "missing"}
            continue
        report = read(path)
        epochs = protocol["diagnosed_seed_grid"] if split == "regression" else protocol["redshifts"]
        wanted = {(seed, z) for seed in protocol["splits"][split] for z in epochs}
        rows = report["snapshots"]
        actual = {(r["seed"], r["redshift"]) for r in rows}
        if (not wanted or actual != wanted or len(actual) != len(rows)
                or report["split"] != split or report["manifest_sha256"] != manifest_hash
                or report["model_sha256"] != model_hash or report["design_sha256"] != model["design_sha256"]
                or not report["expected_coverage_verified"] or report["frozen_before_scoring"] is not True
                or report["teacher_calls_in_inference"] != 0):
            raise ValueError(f"Unmatched experiment, weights, or sky coverage in {path}")
        for row in rows:
            if row["candidate"]["dimension"] != 128 or row["candidate"]["box_len_cMpc"] != 256:
                raise ValueError(f"Incorrect test geometry at seed {row['seed']}, z={row['redshift']}")
        metrics = report["candidate"]
        results[split] = {
            "status": "passed" if report["passed"] else "failed",
            "snapshots": len(rows), "seeds": list(protocol["splits"][split]),
            "active_old_band": metrics["active_shells_by_band"]["previous_physical_band"],
            "every_active_shell_to_half_nyquist": metrics["diagnostic_every_active_shell_to_half_nyquist"],
            "candidate": metrics, "baseline": report["baseline"], "late_structure": report["late_structure_by_seed"],
            "report_sha256": digest(path),
        }

        if split == "regression":
            targeted = diagnosed_cases(rows)
            results[split]["diagnosed_cases"] = targeted
            if not targeted["passed"]:
                results[split]["status"] = "failed"

    complete = all(r["status"] != "missing" for r in results.values())
    passed = complete and all(r["status"] == "passed" for r in results.values())
    return {"complete": complete, "passed": passed, "dimension": 128, "box_len_cMpc": 256,
            "protocol_sha256": digest(protocol_path), "manifest_sha256": manifest_hash,
            "model_sha256": model_hash, "splits": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root.resolve()
    output = root / "reports" / "decision.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = summarize(root)
    except (KeyError, ValueError, FileNotFoundError) as error:
        result = {"complete": False, "passed": False, "error": str(error)}
    with tempfile.NamedTemporaryFile("w", dir=output.parent, delete=False) as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
        temp = stream.name
    os.replace(temp, output)
    print(f"{output}: {'passed' if result['passed'] else 'did not pass'}")
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
