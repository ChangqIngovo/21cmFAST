"""Paired C²-Ray H+He teacher for frozen 21cmFAST L256 escape-fraction inputs."""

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
from research.pc_transfer_emulator.native_replay import replay

from . import c2ray_inputs as inputs
from . import island_validation_data as panel
from .angular_mask_geometry import _periodic_labels

LEDGER_TOL = 1e-9


def _ledger(transport):
    """Compare the final transport pass to both independent emission scales."""
    if not transport["counter_integrity_passed"] or not transport["steps"]:
        raise ValueError("Missing C²-Ray transport counters")
    out = {}
    for budget in ("nominal", "transported"):
        errors = []
        for step in transport["steps"]:
            emitted = step[f"{budget}_emitted_photons"]
            if emitted is None or not math.isfinite(emitted) or emitted < 0:
                raise ValueError(f"Missing or invalid {budget} emission")
            # Excludes secondary ionizations and raw recombination statistics.
            accounted = (
                step["primary_absorptions"]
                + step["boundary_outflow_photons"]
                + step["lls_loss_photons"]
            )
            if not math.isfinite(accounted) or (emitted == 0 and accounted != 0):
                raise ValueError("Invalid photon count")
            errors.append(abs(accounted / emitted - 1) if emitted else 0.0)
        out[f"max_step_{budget}_residual"] = max(errors)
    out["passed"] = bool(max(out.values()) <= LEDGER_TOL)
    return out


def _summarize_arm(state, timing, manifest, capacity, dest, *, pristine=False):
    for key in ("blackbody_temperature_K", "clumping_factor"):
        if timing["physical_controls"].get(key) != manifest[key]:
            raise ValueError(f"Native C²-Ray did not use the requested {key}")
    checks = runner.validate_output(state, manifest)
    if pristine:
        if "transport_diagnostics" in state:
            raise ValueError("Unexpected instrumentation in pristine C²-Ray")
        transport = ledger = None
    else:
        transport = state["transport_diagnostics"]
        ledger = _ledger(transport)
        if len(transport["steps"]) != len(manifest["steps"]):
            raise ValueError("Missing final transport pass")
    rows, powers, labels, epochs = [], [], [], []
    for j, step in enumerate(manifest["steps"]):
        measured = state["fields"]["density_total_cm3"][j]
        proper_cell = step["proper_box_cm"] / manifest["dimension"]
        if not np.allclose(
            measured * proper_cell**3,
            np.asarray(capacity, dtype=np.float64)
            * manifest["mean_native_cell_nuclei"],
            rtol=2e-12,
            atol=0,
        ):
            raise ValueError("C²-Ray gas grid differs from the 21cmFAST input")
        if not step["endpoint"]:
            continue
        z = step["redshift_end"]
        x = 1.0 - state["fields"]["xHII"][j]
        mask = x > 0.9
        sizes = np.bincount(_periodic_labels(mask).ravel())[1:]
        rows.append(
            {
                "z": z,
                "xHI_volume": checks["history"][j]["xHI_volume"],
                "xHI_mass": checks["history"][j]["xHI_mass"],
                "mean_T_K": checks["history"][j]["temperature_volume_mean_K"],
                "neutral_grids": int(mask.sum()),
                "islands": len(sizes),
                "singletons": int((sizes == 1).sum()),
                "largest_island_grids": int(sizes.max(initial=0)),
            }
        )
        powers.append((z, spectra.spectra(x, capacity, box=manifest["box_len_cMpc"])))
        labels.append(x)
        epochs.append(z)
    # Raw binary retains all species, rates, densities and intermediate substeps.
    np.savez_compressed(
        dest / "xHI.npz",
        redshifts=epochs,
        xHI=labels,
        capacity=capacity,
        input_sha256=manifest["input_sha256"],
    )
    if transport is not None:
        runner._write_json(dest / "transport.json", transport)
    runner._write_json(dest / "steps.json", checks["history"])
    runner._write_json(dest / "power.json", powers)
    summary = {
        "state_checks_passed": checks["state_checks_passed"],
        "ledger": ledger,
        "transport_totals": None if pristine else transport["cumulative"],
        "timing": timing,
        "endpoints": rows,
        "native_output_sha256": replay.digest(dest / "native_output.bin"),
        "xHI_sha256": replay.digest(dest / "xHI.npz"),
    }
    runner._write_json(dest / "summary.json", summary)
    return summary, powers


def _paired(output, summaries, powers):
    falling, rising = panel.ARMS
    rows = []
    for low, high in zip(
        summaries[falling]["endpoints"], summaries[rising]["endpoints"], strict=True
    ):
        if low["z"] != high["z"]:
            raise ValueError("Different endpoint clocks")
        rows.append(
            {
                "z": low["z"],
                **{
                    a + "_" + k: v
                    for a, row in ((falling, low), (rising, high))
                    for k, v in row.items()
                    if k != "z"
                },
                "volume_response_pp": 100 * (high["xHI_volume"] - low["xHI_volume"]),
                "mass_response_pp": 100 * (high["xHI_mass"] - low["xHI_mass"]),
            }
        )
    with (output / "response.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if len(rows) < 2:
        return
    matched = []
    for target in (0.9, 0.8, 0.5, 0.3, 0.1, 0.05, 0.01):
        pair = {a: spectra.match_history(powers[a], target) for a in panel.ARMS}
        low, high = (pair[a]["delta2_B"] for a in panel.ARMS)
        ratio = None
        if low is not None and high is not None:
            ratio = [b / a if a > 0 else None for a, b in zip(low, high, strict=True)]
        matched.append(
            {"target_xHI_volume": target, **pair, "rising_over_falling": ratio}
        )
    geometry = {k: powers[falling][0][1][k] for k in spectra.GEOMETRY}
    result = {"geometry": geometry, "crossings": matched}
    runner._write_json(output / "matched_power.json", result)
    return result


def run(
    *,
    matched,
    upstream,
    output,
    seed=107031,
    dimension=16,
    workers=32,
    mode="matched",
    reference_z=8.0,
    redshift=None,
    exposure_myr=None,
    substeps=1,
    clumping=1.0,
    temperature=50000.0,
    prepare_only=False,
):
    """Build once, run the native transport independently on each paired arm."""
    runner.parallel_layout(workers)
    if mode not in inputs.MODES:
        raise ValueError("Unknown source clock")
    if mode == "coeval":
        if (
            redshift not in panel.EPOCHS
            or exposure_myr is None
            or not math.isfinite(exposure_myr)
            or exposure_myr <= 0
        ):
            raise ValueError(
                "coeval requires an archived redshift and positive exposure_myr"
            )
        epochs, reference_z = (redshift,), redshift
    elif redshift is not None or exposure_myr is not None:
        raise ValueError("Use redshift and exposure_myr only with coeval")
    else:
        epochs = panel.EPOCHS
    if not prepare_only and upstream is None:
        raise ValueError("Supply the pinned C²-Ray source tree for native execution")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    pair, ids = inputs.load_pair(matched, seed, dimension, epochs, reference_z)
    box = inputs.native.GEOMETRY["box_len"]
    spec = {
        "mode": mode,
        "box_len": box,
        "substeps": substeps,
        "exposure_myr": exposure_myr,
        "clumping": clumping,
        "temperature": temperature,
    }
    manifests = {}
    for arm in panel.ARMS:
        dest = output / "inputs" / arm
        history = pair[arm]
        manifest = inputs.prepare(history, dest / "input.bin", **spec)
        # Freeze model inputs separately before either C²-Ray run starts.
        np.savez_compressed(
            dest / "source.npz",
            s=history.sources,
            c=history.capacity,
            redshifts=history.redshifts,
            budget_target_mean=history.targets,
        )
        manifest["source_archive_sha256"] = replay.digest(dest / "source.npz")
        manifests[arm] = manifest
        runner._write_json(dest / "input_manifest.json", manifest)
    left, right = (manifests[a] for a in panel.ARMS)
    tolerance = 2e-12 if mode == "matched" else inputs.native.BUDGET_RTOL
    for a, b in zip(left["steps"], right["steps"], strict=True):
        if a["dt_seconds"] != b["dt_seconds"] or not math.isclose(
            a["emitted_photons"], b["emitted_photons"], rel_tol=tolerance
        ):
            raise ValueError("Unequal step budgets")
    config = {
        **spec,
        "reference_z": reference_z,
        "seed": seed,
        "rt_dimension": dimension,
        "source_dimension": inputs.native.GEOMETRY["dimension"],
        "revision": os.environ.get("PC_C2RAY_REVISION"),
        "c2ray_commit": build.UPSTREAM_COMMIT,
        "audit_sha256": inputs.AUDIT_SHA,
        "template_sha256": replay.TEMPLATE_SHA,
        "matched": str(Path(matched).resolve()),
        "inputs": ids,
        "density": "fixed overdensity with proper (1+z)^3 dilution",
        "source_mapping": "block mean on common mesh, one emitter per active grid",
        "initial_redshift": left["initial"][0],
        "solver": "native C2-Ray H+He, thermal",
        "control_only": True,
        "training_certified": False,
    }
    runner._write_json(output / "pair.json", config)
    if prepare_only:
        return config
    executable = runner._build(Path(upstream), output / "build", left)
    summaries, powers = {}, {}
    for arm in panel.ARMS:
        dest = output / arm
        binary = output / "inputs" / arm / "input.bin"
        if replay.digest(binary) != manifests[arm]["input_sha256"]:
            raise ValueError("Changed C²-Ray driver input")
        state, timing = runner._launch(executable, binary, dest, workers)
        summaries[arm], powers[arm] = _summarize_arm(
            state, timing, manifests[arm], pair[arm].capacity, dest
        )
        del state
    _paired(output, summaries, powers)
    report = {
        "seed": seed,
        "mode": mode,
        "dimension": dimension,
        "epochs": len(summaries["falling"]["endpoints"]),
        "complete": True,
        "ledger_tolerance": LEDGER_TOL,
        "ledger_passed": all(s["ledger"]["passed"] for s in summaries.values()),
        "training_certified": False,
        "arms": {
            a: {k: v for k, v in row.items() if k != "endpoints"}
            for a, row in summaries.items()
        },
    }
    runner._write_json(output / "summary.json", report)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--matched", type=Path, required=True)
    cli.add_argument("--upstream", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=32)
    cli.add_argument("--seed", type=int, choices=panel.SEEDS, default=107031)
    cli.add_argument("--dimension", type=int, choices=(16, 32, 64, 128), default=16)
    cli.add_argument("--mode", choices=inputs.MODES, default="matched")
    cli.add_argument("--redshift", type=float)
    cli.add_argument("--reference-z", type=float, default=8.0)
    cli.add_argument("--exposure-myr", type=float)
    cli.add_argument("--substeps", type=int, default=1)
    cli.add_argument("--clumping", type=float, default=1.0)
    cli.add_argument(
        "--temperature",
        help="Blackbody effective temperature in K",
        type=float,
        default=50000.0,
    )
    cli.add_argument("--prepare-only", action="store_true")
    args = cli.parse_args()
    logging.basicConfig(level=logging.INFO)
    result = run(**vars(args))
    print(
        json.dumps(
            {
                "output": str(args.output),
                "native_completed": result.get("complete", False),
                "ledger_passed": result.get("ledger_passed"),
                "training_certified": False,
            }
        )
    )


if __name__ == "__main__":
    main()
