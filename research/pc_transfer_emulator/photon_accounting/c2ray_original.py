"""Replay a matched 21cmFAST pilot using the uninstrumented upstream C²-Ray kernel."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
from pathlib import Path

import numpy as np

from research.c2ray_teacher import build, runner
from research.pc_transfer_emulator.budget_match import spectra

from . import c2ray_inputs as inputs
from . import c2ray_matched as adapted
from . import island_validation_data as panel
from .angular_mask_geometry import _periodic_labels

REFERENCE_Z = 8.0
PILOT_REVISION = "fbe1124c576719c86b37d92b58e785e42f28e274"
CONFIG = ("dimension", "helium_number_fraction", "omega_m", "omega_b", "h")


def _load(path):
    return json.loads(path.read_text())


def _require(record, **expected):
    for key, value in expected.items():
        if key not in record or record[key] != value:
            raise ValueError(f"Different C²-Ray parameter {key}, expected {value!r}")


def _verify(path, expected):
    if build.sha256(path) != expected:
        raise ValueError(f"Changed file digest for {path}")


def _check_layout(timing, workers):
    ranks, threads = runner.parallel_layout(workers)
    _require(timing, workers=workers, mpi_ranks=ranks, omp_threads=threads)
    _require(
        timing["physical_controls"],
        blackbody_temperature_K=50000.0,
        clumping_factor=1.0,
    )


def _read_pilot(root, workers):
    """Bind the old solver outputs to the actual input files before any replay."""
    pair, report = _load(root / "pair.json"), _load(root / "summary.json")
    revision = os.getenv("PC_C2RAY_REVISION")
    if pair["revision"] not in (PILOT_REVISION, revision):
        raise ValueError("Unrecognized pilot revision")
    _require(
        pair,
        mode="matched",
        seed=107031,
        substeps=1,
        reference_z=REFERENCE_Z,
        source_dimension=inputs.native.GEOMETRY["dimension"],
        rt_dimension=16,
        initial_redshift=inputs.STARTUP_Z,
        box_len=256,
        temperature=50000,
        clumping=1,
        c2ray_commit=build.UPSTREAM_COMMIT,
        audit_sha256=inputs.AUDIT_SHA,
        template_sha256=inputs.replay.TEMPLATE_SHA,
    )
    _require(
        report,
        complete=True,
        mode="matched",
        seed=107031,
        dimension=16,
        epochs=len(panel.EPOCHS),
    )
    for z, ids in zip(panel.EPOCHS, pair["inputs"], strict=True):
        panel.check_pair(*(ids[a] for a in panel.ARMS))
        for arm in panel.ARMS:
            _require(ids[arm], seed=107031, z=z, **panel.SCENARIOS["fid_" + arm])
    cases = {}
    for arm in panel.ARMS:
        folder, dest = root / "inputs" / arm, root / arm
        manifest = _load(folder / "input_manifest.json")
        _require(
            manifest,
            mode="matched",
            transport="native",
            thermal_evolution=True,
            dimension=16,
            box_len_cMpc=256,
            substeps=1,
            reference_z=REFERENCE_Z,
            step_count=len(panel.EPOCHS),
            blackbody_temperature_K=50000,
            clumping_factor=1,
        )
        if (
            tuple(r["redshift_end"] for r in manifest["steps"] if r["endpoint"])
            != panel.EPOCHS
        ):
            raise ValueError("Mismatched redshift schedule")
        summary = report["arms"][arm]
        _require(_load(dest / "summary.json"), **summary)
        _check_layout(summary["timing"], workers)
        binary = folder / "input.bin"
        _verify(binary, manifest["input_sha256"])
        _verify(folder / "source.npz", manifest["source_archive_sha256"])
        _verify(dest / "native_output.bin", summary["native_output_sha256"])
        _verify(dest / "xHI.npz", summary["xHI_sha256"])
        with np.load(folder / "source.npz", allow_pickle=False) as source:
            capacity = source["c"]
            _require(
                manifest,
                capacity_sha256=inputs.array_hash(capacity),
                source_sha256=inputs.array_hash(source["s"]),
            )
        state = build.read_output(dest / "native_output.bin")
        runner.validate_output(state, manifest)
        with np.load(dest / "xHI.npz", allow_pickle=False) as labels:
            if (
                labels["input_sha256"].item() != manifest["input_sha256"]
                or not np.array_equal(labels["capacity"], capacity)
                or not np.array_equal(labels["redshifts"], panel.EPOCHS)
                or not np.array_equal(labels["xHI"], 1.0 - state["fields"]["xHII"])
            ):
                raise ValueError("Pilot xHI archive does not match input and output")
        cases[arm] = (binary, manifest, capacity, state)
    left, right = (cases[a][1] for a in panel.ARMS)
    for key in (*CONFIG, "initial", "capacity_sha256"):
        _require(right, **{key: left[key]})
    for a, b in zip(left["steps"], right["steps"], strict=True):
        _require(b, dt_seconds=a["dt_seconds"], proper_box_cm=a["proper_box_cm"])
        if not math.isclose(a["emitted_photons"], b["emitted_photons"], rel_tol=2e-12):
            raise ValueError("Unequal emission budgets")
    return cases, pair, report


def _build_original(upstream, folder, manifest, other, *, catalog=False):
    config = {k: manifest[k] for k in CONFIG}
    _require(
        other,
        **config,
        upstream_commit=build.UPSTREAM_COMMIT,
        mpi=True,
        transport="native",
        diagnostics_enabled=True,
    )
    executable = build.build_backend(
        upstream,
        folder,
        **config,
        mpi=True,
        compiler=os.getenv("MPIFC"),
        transport="native",
        diagnostics=False,
        portable_logging=False,
        pristine=True,
        catalog=catalog,
    )
    native = _load(folder / "build_manifest.json")
    _require(
        native,
        **config,
        upstream_commit=build.UPSTREAM_COMMIT,
        pristine=True,
        mpi=True,
        transport="native",
        diagnostics_enabled=False,
        configuration_sha256=other["configuration_sha256"],
        compiler_version=other["compiler_version"],
        pristine_upstream_sha256=other["pristine_upstream_sha256"],
        compiled_upstream_sha256=other["pristine_upstream_sha256"],
    )
    for key in ("logging_format_patch", "runtime_physics_configuration"):
        _require(native[key], enabled=False)
        _require(other[key], enabled=True)
    if not native["compiled_upstream_sha256"] or not native["configuration_sha256"]:
        raise ValueError("Missing provenance for the original kernel")
    if catalog:
        _require(
            native,
            input_driver="catalog_driver.F90",
            driver_sha256=build.sha256(build.HERE / "catalog_driver.F90"),
        )

    def flags(record):
        return {
            tuple(
                v
                for v in command[: command.index("-c")]
                if v not in ("-DC2_DIAGNOSTICS", "-DC2_PRISTINE")
            )
            for command in record["commands"]
            if "-c" in command
        }

    if len(flags(native)) != 1 or flags(native) != flags(other):
        raise ValueError("Different compiler options")
    return executable


def _power(original, candidate, gas, box):
    """Raw and separately mean-normalized B power, using the original denominator."""
    a, b = (spectra.spectra(x, gas, box) for x in (original, candidate))
    spectra._same_shells(a, b)
    primary = np.asarray(a["primary_shell"], dtype=bool)
    ref, test = (np.asarray(s["delta2_B"])[primary] for s in (a, b))
    left, right = (float(np.mean(x * gas)) for x in (original, candidate))
    valid = ref > 0
    ratios = test[valid] / ref[valid]
    norm = ratios * (left / right) ** 2 if left > 0 and right > 0 else np.array([])
    return {
        "primary_shells": len(ref),
        "raw_defined": len(ratios),
        "normalized_defined": len(norm),
        "max_raw_error_pct": 100 * float(np.max(abs(ratios - 1)))
        if ratios.size
        else None,
        "max_normalized_error_pct": 100 * float(np.max(abs(norm - 1)))
        if norm.size
        else None,
        "both_primary_pass_5pct": bool(
            len(ref)
            and len(norm) == len(ref)
            and all(np.all((r >= 0.95) & (r <= 1.05)) for r in (ratios, norm))
        )
        if left > 0
        else None,
    }


def _unmatched(mask, other):
    labels = _periodic_labels(mask)
    return int(labels.max()) - int(np.count_nonzero(np.unique(labels[other])))


def _compare(arm, original, candidate, gas, manifest):
    # A large late-time maximum can hide a significant early rate difference.
    # Apply the native field tolerances independently at each epoch.
    checks = {"passed": True, "fields": {}}
    rows = []
    for j, step in enumerate(manifest["steps"]):
        single = runner.compare_parallel_outputs(
            *(
                {"fields": {k: v[j] for k, v in s["fields"].items()}}
                for s in (original, candidate)
            )
        )
        checks["relative_tolerance"] = single["relative_tolerance"]
        checks["passed"] &= single["passed"]
        failed = []
        for key, entry in single["fields"].items():
            stats = checks["fields"].setdefault(
                key, {"failed_epochs": 0, "max_abs": 0.0, "max_normalized": 0.0}
            )
            stats["max_abs"] = max(
                stats["max_abs"], entry["maximum_absolute_difference"]
            )
            stats["max_normalized"] = max(
                stats["max_normalized"], entry["maximum_normalized_difference"]
            )
            if not entry["passed"]:
                failed.append(key)
                stats["failed_epochs"] += 1
        x, y = (1.0 - s["fields"]["xHII"][j] for s in (original, candidate))
        mx, my = x > 0.9, y > 0.9
        rows.append(
            {
                "arm": arm,
                "z": step["redshift_end"],
                "fields_outside_tolerance": " ".join(failed),
                "original_xHI_volume": float(x.mean()),
                "adapted_xHI_volume": float(y.mean()),
                "original_xHI_mass": float(np.average(x, weights=gas)),
                "adapted_xHI_mass": float(np.average(y, weights=gas)),
                "MAE_xHI": float(np.mean(abs(y - x))),
                "max_abs_delta_xHI": float(np.max(abs(y - x))),
                "changed_neutral_grids": int(np.count_nonzero(mx != my)),
                "missed_islands": _unmatched(mx, my),
                "false_islands": _unmatched(my, mx),
                "original_mean_T_K": float(
                    original["fields"]["temperature_K"][j].mean()
                ),
                "adapted_mean_T_K": float(
                    candidate["fields"]["temperature_K"][j].mean()
                ),
                "original_native_totrec": original["steps"][j]["native_totrec"],
                "adapted_native_totrec": candidate["steps"][j]["native_totrec"],
                **_power(x, y, gas, manifest["box_len_cMpc"]),
            }
        )
    return checks, rows


def _responses(rows):
    for low, high in zip(*(rows[arm] for arm in panel.ARMS), strict=True):
        _require(low, z=high["z"])
        row = {"z": low["z"]}
        for weight in ("volume", "mass"):
            for version in ("original", "adapted"):
                key = version + "_xHI_" + weight
                row[f"{version}_{weight}_pp"] = 100 * (high[key] - low[key])
            row[f"delta_{weight}_pp"] = (
                row[f"adapted_{weight}_pp"] - row[f"original_{weight}_pp"]
            )
        yield row


def _matched_ratios(reference, cases):
    """Compare the slope response in Fourier space at the same volume xHI."""
    histories = {}
    for arm, (_, manifest, gas, state) in cases.items():
        histories[arm] = [
            (
                step["redshift_end"],
                spectra.spectra(1 - x, gas, manifest["box_len_cMpc"]),
            )
            for step, x in zip(manifest["steps"], state["fields"]["xHII"], strict=True)
        ]
        _require(histories[arm][0][1], **reference["geometry"])
    geometry = reference["geometry"]
    for crossing in reference["crossings"]:
        target = crossing["target_xHI_volume"]
        other = {a: spectra.match_history(histories[a], target) for a in panel.ARMS}
        for j, k in enumerate(geometry["k_cMpc_inv"]):
            row = {
                "target_xHI_volume": target,
                "k_cMpc_inv": k,
                "primary_shell": geometry["primary_shell"][j],
            }
            for version, pair in (("original", crossing), ("adapted", other)):
                for arm in panel.ARMS:
                    row[f"{version}_{arm}_status"] = pair[arm]["status"]
                    row[f"{version}_{arm}_z"] = pair[arm]["z_at_xhi"]
                low, high = (pair[arm]["delta2_B"] for arm in panel.ARMS)
                row[version + "_R"] = (
                    high[j] / low[j]
                    if low is not None and high is not None and low[j] > 0
                    else None
                )
            row["delta_R"] = (
                row["adapted_R"] - row["original_R"]
                if row["adapted_R"] is not None and row["original_R"] is not None
                else None
            )
            yield row


def _csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(*, matched=None, pilot=None, output, upstream, workers=32):
    """Reuse a completed adapter run or make both runs from one archived pair."""
    if (matched is None) == (pilot is None):
        raise ValueError("Supply exactly one pilot or matched archive")
    runner.parallel_layout(workers)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    if pilot is None:
        pilot = output / "adapted"
        adapted.run(
            matched=matched,
            upstream=upstream,
            output=pilot,
            workers=workers,
            reference_z=REFERENCE_Z,
        )
    pilot = Path(pilot).resolve()
    cases, pair, report = _read_pilot(pilot, workers)
    executable = _build_original(
        Path(upstream),
        output / "build",
        cases["falling"][1],
        _load(pilot / "build/build_manifest.json"),
    )

    def execute(arm, dest):
        binary, manifest, _, _ = cases[arm]
        _verify(binary, manifest["input_sha256"])
        state, timing = runner._launch(executable, binary, dest, workers)
        _verify(binary, manifest["input_sha256"])
        return state, timing, manifest["input_sha256"]

    return _compare_runs(pilot, output, workers, cases, pair, report, execute)


def _compare_runs(pilot, output, workers, cases, pair, report, execute, *, audit=None):
    """Apply identical field checks to a binary replay or independent catalog."""
    summaries, powers, arms, rows = {}, {}, {}, {}
    for arm, (_, manifest, gas, candidate) in cases.items():
        dest = output / arm
        state, timing, digest = execute(arm, dest)
        _check_layout(timing, workers)
        old = report["arms"][arm]["timing"]
        for key in (
            "sed_table_photons_over_nominal",
            "sed_transport_photons_over_nominal",
            "sed_omitted_tail_photons_over_nominal",
        ):
            if not math.isclose(timing[key], old[key], rel_tol=2e-12, abs_tol=1e-15):
                raise ValueError(f"Different measured {key}")
        summaries[arm], powers[arm] = adapted._summarize_arm(
            state, timing, dict(manifest, input_sha256=digest), gas, dest, pristine=True
        )
        checks, rows[arm] = _compare(arm, state, candidate, gas, manifest)
        arms[arm] = {
            "input_sha256": digest,
            "adapted_input_sha256": manifest["input_sha256"],
            "original_output_sha256": summaries[arm]["native_output_sha256"],
            "adapted_output_sha256": report["arms"][arm]["native_output_sha256"],
            "original_seconds": timing["seconds"],
            "adapted_seconds": old["seconds"],
            "comparison": checks,
        }
    matched_original = adapted._paired(output, summaries, powers)
    _csv(
        output / "matched_ratio_comparison.csv",
        list(_matched_ratios(matched_original, cases)),
    )
    epochs = [row for arm in panel.ARMS for row in rows[arm]]
    response = list(_responses(rows))
    _csv(output / "comparison.csv", epochs)
    _csv(output / "response_comparison.csv", response)
    summary = {
        "complete": True,
        "input_mode": "independent_catalog" if audit is not None else "shared_binary",
        "inputs_agree": audit["passed"] if audit is not None else True,
        "fields_exactly_equal": all(
            v["max_abs"] == 0
            for a in arms.values()
            for v in a["comparison"]["fields"].values()
        ),
        "training_certified": False,
        "adapted_directory": str(pilot),
        "adapted_revision": pair["revision"],
        "revision": os.getenv("PC_C2RAY_REVISION"),
        "upstream_commit": build.UPSTREAM_COMMIT,
        "seed": pair["seed"],
        "epochs_per_arm": len(response),
        "arms": arms,
        "original_ledger_passed": None,
        "adapted_ledger_passed": report["ledger_passed"],
        "fields_agree": all(a["comparison"]["passed"] for a in arms.values()),
        "max_abs_delta_xHI": max(r["max_abs_delta_xHI"] for r in epochs),
        "changed_neutral_grids": sum(r["changed_neutral_grids"] for r in epochs),
        "missed_islands": sum(r["missed_islands"] for r in epochs),
        "false_islands": sum(r["false_islands"] for r in epochs),
        "power_passed": sum(r["both_primary_pass_5pct"] is True for r in epochs),
        "power_undefined": sum(
            r["normalized_defined"] < r["primary_shells"] for r in epochs
        ),
        "power_total": len(epochs),
        **{
            k: max((r[k] for r in epochs if r[k] is not None), default=None)
            for k in ("max_raw_error_pct", "max_normalized_error_pct")
        },
        **{
            f"max_abs_delta_{w}_response_pp": max(
                abs(r[f"delta_{w}_pp"]) for r in response
            )
            for w in ("volume", "mass")
        },
    }
    if audit is not None:
        summary["max_input_relative_error"] = audit["max_input_relative_error"]
        summary["max_reader_relative_error"] = audit["max_reader_relative_error"]
    runner._write_json(
        output / "overview.json", {k: v for k, v in summary.items() if k != "arms"}
    )
    runner._write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--pilot", type=Path)
    choice.add_argument("--matched", type=Path)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    logging.basicConfig(level=logging.INFO)
    result = run(**vars(parser.parse_args()))
    print(json.dumps({k: v for k, v in result.items() if k != "arms"}, allow_nan=False))


if __name__ == "__main__":
    main()
