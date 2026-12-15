"""Regenerate stock 21cmFAST ES coevals for the matched L256 C²-Ray pilot.

The archive provides the effective POP2_ION for each arm and epoch and
independent fingerprints. Every output comes from a fresh native replay.
The ES density evolves, whereas the pilot dilutes a fixed z=8 overdensity.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from research.pc_transfer_emulator.budget_match import native
from research.pc_transfer_emulator.native_replay import replay

from . import c2ray_inputs as inputs
from . import island_validation_data as panel


def _regenerate(task):
    matched, output, seed, z, arm = task
    # Validate the source, density, effective yield, template, flat budget
    # and archive SHA against exactly the same anchors as the pilot.
    meta = inputs._snapshot(matched, seed, z, arm, inputs.audit_rows(seed))[2]
    folder = panel._folder(matched, seed, z, arm)
    prior = json.loads((folder / "stock_receipt.json").read_text())
    dest = output / arm
    geometry = native.GEOMETRY
    overrides = {
        "F_ESC10_ACG": meta["log10_fesc10"],
        "ALPHA_ESC": meta["alpha_esc"],
        "POP2_ION": meta["effective_pop2_ion"],
    }
    # A separate empty directory is essential: yield changes between coevals
    # and replay() can reuse cached snapshots in an existing run.
    with TemporaryDirectory(dir=dest, prefix=f".z{z:g}-") as tmp:
        stage = Path(tmp) / "replay"
        replay.replay(
            seed,
            geometry["dimension"],
            geometry["highres_dimension"],
            geometry["box_len"],
            [z],
            stage,
            astro_overrides=overrides,
        )
        run = json.loads((stage / "native_run.json").read_text())
        path, receipt = native._coeval(stage, run, z)
        if (
            receipt["identity"] != prior["identity"]
            or receipt["initial_density_sha256"] != meta["ic_sha256"]
        ):
            raise ValueError(
                f"Native runtime, parameters or initial conditions changed at {folder}"
            )
        for key in ("s", "c", "x"):
            if receipt["array_sha256"][key] != prior["array_sha256"][key]:
                raise ValueError(f"Regenerated {key} differs from {folder}")
        path.rename(dest / path.name)
        info = path.with_suffix(".json")
        info.rename(dest / info.name)
    print(f"Verified fresh ES seed={seed} {arm} z={z:g}", flush=True)
    return meta, receipt


def run(*, matched, output, seed=107031, workers=1):
    """Run independent single-thread stock coevals in parallel processes."""
    if not 1 <= workers <= min(32, int(os.environ.get("PBS_NCPUS", "32"))):
        raise ValueError("Invalid worker count for this allocation")
    if seed not in panel.SEEDS or replay.digest(replay.TEMPLATE) != replay.TEMPLATE_SHA:
        raise ValueError("Unregistered seed or changed native template")
    matched, output = Path(matched).resolve(), Path(output).resolve()
    if matched == output or matched in output.parents:
        raise ValueError("Write the new ES run outside the frozen archive")
    output.mkdir(parents=True, exist_ok=False)
    for arm in panel.ARMS:
        (output / arm).mkdir()
    tasks = [
        (matched, output, seed, z, arm) for z in panel.EPOCHS for arm in panel.ARMS
    ]
    start = perf_counter()
    if workers == 1:
        results = list(map(_regenerate, tasks))
    else:
        # Avoid forking a process with initialized native thread pools.
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            results = list(pool.map(_regenerate, tasks))
    pairs, snapshots = [], []
    records = iter(results)
    for z in panel.EPOCHS:
        pair, snapshot = {}, {}
        for arm in panel.ARMS:
            pair[arm], snapshot[arm] = next(records)
            if (pair[arm]["arm"], pair[arm]["z"]) != (arm, z):
                raise ValueError("Native replay task order changed")
        panel.check_pair(pair["falling"], pair["rising"])
        if pairs and pair["falling"]["ic_sha256"] != pairs[0]["falling"]["ic_sha256"]:
            raise ValueError("Initial conditions changed between epochs")
        pairs.append(pair)
        snapshots.append(snapshot)
    template = json.loads(replay.TEMPLATE.read_text())
    manifest = {
        "complete": True,
        "revision": os.environ.get("PC_C2RAY_REVISION"),
        "seed": seed,
        "geometry": native.GEOMETRY,
        "template_sha256": replay.TEMPLATE_SHA,
        "audit_sha256": inputs.AUDIT_SHA,
        "matched": str(matched),
        "redshifts": list(panel.EPOCHS),
        "solver": "stock 21cmFAST ES, independent matched-yield coevals",
        "density": "evolving 21cmFAST overdensity at each coeval",
        "astro_options": template["astro_options"],
        "workers": workers,
        "wall_seconds_including_io": perf_counter() - start,
        "inputs": pairs,
        "snapshots": snapshots,
    }
    stage = output / "manifest.tmp"
    stage.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    stage.rename(output / "manifest.json")
    return manifest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--matched", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--seed", type=int, choices=panel.SEEDS, default=107031)
    cli.add_argument("--workers", type=int, default=1)
    run(**vars(cli.parse_args()))


if __name__ == "__main__":
    main()
