"""Fresh L256 stock ES controls, calibrated on the actual RT grid."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from research.pc_transfer_emulator.budget_match import native
from research.pc_transfer_emulator.fesc_validation import native as fesc
from research.pc_transfer_emulator.native_replay import replay

from . import island_validation_data as panel

SEED = 107031
DIMENSIONS = (16, 24, 32)


def _stock(folder, geometry, epochs, params):
    replay.replay(
        SEED,
        geometry["dimension"],
        geometry["highres_dimension"],
        geometry["box_len"],
        epochs,
        folder,
        astro_overrides=params,
    )
    run = json.loads((folder / "native_run.json").read_text())
    expected = {
        "seed": SEED,
        "geometry": geometry,
        "native_template_sha256": replay.TEMPLATE_SHA,
        "astro_overrides": params,
    }
    if any(run["identity"][k] != v for k, v in expected.items()):
        raise ValueError("Native geometry, seed, template or parameters changed")
    return run


def _series(task):
    # One IC generation per uncalibrated series. Only the matched yields
    # vary with redshift and require separate stock calls at each epoch.
    folder, geometry, arm = task
    params = fesc.escape_parameters(**panel.SCENARIOS["fid_" + arm])
    run = _stock(folder, geometry, panel.EPOCHS, params)
    means, densities = [], []
    for z in panel.EPOCHS:
        path, receipt = native._coeval(folder, run, z)
        with np.load(path, allow_pickle=False) as grids:
            means.append(native._mean(grids["s"]))
        densities.append(receipt["array_sha256"]["c"])
    return run, means, densities


def _match(task):
    output, arm, z, run, original, target, base_yield = task
    path, prior = native._coeval(output / "base" / arm, run, z)
    effective = base_yield * native.yield_factor(original, target)
    identity = run["identity"]
    params = dict(identity["astro_overrides"], POP2_ION=effective)
    dest = output / arm
    with TemporaryDirectory(dir=dest, prefix=f".z{z:g}-") as tmp:
        stage = Path(tmp) / "coeval"
        new = _stock(stage, identity["geometry"], [z], params)
        if new["initial_density_sha256"] != run["initial_density_sha256"] or new[
            "identity"
        ] != dict(identity, astro_overrides=params):
            raise ValueError("Matched coeval changed initial conditions or runtime")
        result, receipt = native._coeval(stage, new, z)
        if prior["array_sha256"]["c"] != receipt["array_sha256"]["c"]:
            raise ValueError(f"Density changed on recalibration at {arm} z={z:g}")
        with (
            np.load(path, allow_pickle=False) as before,
            np.load(result, allow_pickle=False) as after,
        ):
            metrics = native.measure_match(before["s"], after["s"], target)
        result.rename(dest / result.name)
        result.with_suffix(".json").rename(dest / result.with_suffix(".json").name)
    print(f"Native ES {arm} z={z:g} POP2_ION={effective:.9g}", flush=True)
    return receipt, metrics


def run(*, output, dimension=24, workers=8):
    """Generate all matched ES coevals without resampling or reusing old grids."""
    if dimension not in DIMENSIONS:
        raise ValueError(f"Unsupported ES dimension {dimension}")
    if not 1 <= workers <= min(32, int(os.environ.get("PBS_NCPUS", "32"))):
        raise ValueError("Invalid ES worker count for this allocation")
    if replay.digest(replay.TEMPLATE) != replay.TEMPLATE_SHA:
        raise ValueError("Changed 21cmFAST template")
    template = json.loads(replay.TEMPLATE.read_text())
    base_yield = template["astro_params"]["POP2_ION"]
    geometry = dict(native.GEOMETRY, dimension=dimension)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for arm in panel.ARMS:
        (output / arm).mkdir()
    start = perf_counter()
    pool = (
        ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        )
        if workers > 1
        else nullcontext()
    )
    with pool as executor:
        mapper = map if executor is None else executor.map
        names = ("flat", *panel.ARMS)
        jobs = [(output / "base" / a, geometry, a) for a in names]
        series = dict(zip(names, mapper(_series, jobs), strict=True))
        reference, targets, densities = series["flat"]
        ic = reference["initial_density_sha256"]
        if np.any(np.diff(targets) < 0):
            raise ValueError("Flat cumulative photon budget decreased")
        for arm in panel.ARMS:
            record, _, hashes = series[arm]
            if (
                ic != record["initial_density_sha256"]
                or hashes != densities
                or reference["identity"]["native_runtime"]
                != record["identity"]["native_runtime"]
            ):
                raise ValueError("Different initial conditions, density or runtime")
        tasks = [
            (output, a, z, series[a][0], series[a][1][i], targets[i], base_yield)
            for i, z in enumerate(panel.EPOCHS)
            for a in panel.ARMS
        ]
        rows = iter(mapper(_match, tasks))
        snapshots, calibration = [], []
        for _ in panel.EPOCHS:
            matched = {a: next(rows) for a in panel.ARMS}
            snapshots.append({a: record for a, (record, _) in matched.items()})
            calibration.append({a: metrics for a, (_, metrics) in matched.items()})
    manifest = {
        "complete": True,
        "revision": os.environ.get("PC_C2RAY_REVISION"),
        "seed": SEED,
        "geometry": geometry,
        "redshifts": list(panel.EPOCHS),
        "template_sha256": replay.TEMPLATE_SHA,
        "ic_sha256": ic,
        "targets": targets,
        "snapshots": snapshots,
        "calibration": calibration,
        "astro_options": template["astro_options"],
        "solver": "stock 21cmFAST ES, native-grid flat-budget calibration",
        "density": "evolving 21cmFAST at each endpoint",
        "workers": workers,
        "wall_seconds_including_io": perf_counter() - start,
    }
    stage = output / "manifest.tmp"
    stage.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    stage.rename(output / "manifest.json")
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--dimension", type=int, choices=DIMENSIONS, default=24)
    cli.add_argument("--workers", type=int, default=8)
    run(**vars(cli.parse_args()))
