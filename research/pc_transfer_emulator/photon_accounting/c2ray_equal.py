"""Run native C²-Ray on the evolving gas and sources of fresh same-grid ES runs."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from research.c2ray_teacher import build, runner
from research.pc_transfer_emulator.budget_match import native
from research.pc_transfer_emulator.native_replay import replay

from . import c2ray_es_compare as compare
from . import c2ray_inputs as inputs
from . import island_validation_data as panel
from .c2ray_equal_es import DIMENSIONS, SEED
from .c2ray_matched import LEDGER_TOL, _ledger


def _read(path):
    return json.loads(path.read_text())


def _load(es):
    """Read the native grids without any smoothing or resolution conversion."""
    info = _read(es / "manifest.json")
    n = info["geometry"]["dimension"]
    if (
        not info["complete"]
        or n not in DIMENSIONS
        or info["geometry"] != dict(native.GEOMETRY, dimension=n)
        or info["seed"] != SEED
        or info["template_sha256"] != replay.TEMPLATE_SHA
        or replay.digest(replay.TEMPLATE) != replay.TEMPLATE_SHA
        or info["astro_options"] != _read(replay.TEMPLATE)["astro_options"]
        or info["redshifts"] != list(panel.EPOCHS)
        or len(info["targets"]) != len(panel.EPOCHS)
    ):
        raise ValueError("Invalid same-grid ES manifest")
    result = {}
    for arm in panel.ARMS:
        rows = []
        for z, snap in zip(panel.EPOCHS, info["snapshots"], strict=True):
            path = es / arm / f"z{z:g}.npz"
            receipt = snap[arm]
            ident = receipt["identity"]
            params = ident["astro_overrides"]
            scenario = panel.SCENARIOS["fid_" + arm]
            if (
                _read(path.with_suffix(".json")) != receipt
                or receipt["z"] != z
                or receipt["initial_density_sha256"] != info["ic_sha256"]
                or ident["geometry"] != info["geometry"]
                or ident["seed"] != SEED
                or ident["native_template_sha256"] != replay.TEMPLATE_SHA
                or params["ALPHA_ESC"] != scenario["alpha_esc"]
                or params["F_ESC10_ACG"] != scenario["log10_fesc10"]
                or replay.digest(path) != receipt["archive_sha256"]
            ):
                raise ValueError(f"Invalid native ES receipt for {path}")
            with np.load(path, allow_pickle=False) as f:
                grids = {k: f[k] for k in ("x", "c", "s")}
            if (
                any(
                    a.shape != (n, n, n) or not np.isfinite(a).all()
                    for a in grids.values()
                )
                or replay.fingerprint(grids) != receipt["array_sha256"]
                or np.any((grids["x"] < 0) | (grids["x"] > 1))
            ):
                raise ValueError(f"Invalid native ES grid in {path}")
            rows.append(grids)
        x, c, s = (
            np.stack([r[k] for r in rows]).astype(float) for k in ("x", "c", "s")
        )
        result[arm] = (
            inputs.History(
                np.array(panel.EPOCHS), s, c, np.array(info["targets"]), None
            ),
            x,
        )
    if not np.array_equal(result["falling"][0].capacity, result["rising"][0].capacity):
        raise ValueError("The two slopes have different density histories")
    return info, result


def _check_rt(state, manifest, history):
    checks = runner.validate_output(state, manifest)
    volume = np.array([r["proper_box_cm"] for r in state["steps"]]) ** 3
    recovered = state["fields"]["density_total_cm3"] * volume[:, None, None, None]
    recovered /= manifest["dimension"] ** 3 * manifest["mean_native_cell_nuclei"]
    count = manifest["substeps"]
    expected = np.repeat(np.arange(len(history.redshifts)), count)
    if (
        not np.array_equal([s["endpoint_index"] for s in manifest["steps"]], expected)
        or not np.array_equal(
            [s["endpoint"] for s in manifest["steps"]],
            np.arange(1, len(expected) + 1) % count == 0,
        )
        or not np.allclose(recovered, history.capacity[expected], rtol=2e-12, atol=0)
        or not np.array_equal(
            [s["redshift_end"] for s in manifest["steps"] if s["endpoint"]],
            history.redshifts,
        )
        or manifest["source_sha256"] != inputs.array_hash(history.sources)
        or manifest["capacity_sha256"] != inputs.array_hash(history.capacity)
    ):
        raise ValueError("ES and C²-Ray sources, epochs or cell-wise densities differ")
    return checks


def _residuals(transport):
    """Report two different emission conventions without forcing agreement."""
    if not transport["counter_integrity_passed"]:
        raise ValueError("Native counter readback failed")
    results = {}
    for scale in ("nominal", "transported"):
        key = f"photon_residual_over_{scale}_emitted"
        rows = [s for s in transport["steps"] if s[key] is not None]
        if not rows or any(
            s[key] is None and s[f"{scale}_emitted_photons"] != 0
            for s in transport["steps"]
        ):
            raise ValueError(f"Missing {scale} photon diagnostic")
        worst = max(rows, key=lambda r: abs(r[key]))
        results[scale] = {
            "peak_signed_residual": worst[key],
            "peak_step": worst["step"],
            "cumulative_signed_residual": transport["cumulative"][key],
        }
    return results


def simulate(*, es, rt, upstream, workers=32):
    runner.parallel_layout(workers)
    es, rt, upstream = (Path(x).resolve() for x in (es, rt, upstream))
    info, stock = _load(es)
    rt.mkdir(parents=True, exist_ok=False)
    manifests = {}
    for arm, (history, _) in stock.items():
        dest = rt / "inputs" / arm
        m = inputs.prepare(
            history,
            dest / "input.bin",
            mode="matched",
            box_len=compare.BOX,
            evolving=True,
        )
        runner._write_json(dest / "input_manifest.json", m)
        manifests[arm] = m
    left, right = manifests.values()
    for a, b in zip(left["steps"], right["steps"], strict=True):
        if a["dt_seconds"] != b["dt_seconds"] or not math.isclose(
            a["emitted_photons"], b["emitted_photons"], rel_tol=2e-12
        ):
            raise ValueError("Mismatched interval clocks or luminosity budgets")
    run = {
        "revision": os.environ.get("PC_C2RAY_REVISION"),
        "es_manifest_sha256": replay.digest(es / "manifest.json"),
        "ic_sha256": info["ic_sha256"],
        "geometry": info["geometry"],
        "seed": SEED,
        "epochs": len(panel.EPOCHS),
        "c2ray_commit": build.UPSTREAM_COMMIT,
        "transport": "native",
        "density": left["density_time_sampling"],
        "state_update": "Eulerian fractions and temperature carried without gas advection",
        "arms": {},
    }
    runner._write_json(rt / "pair.json", run)
    exe = runner._build(upstream, rt / "build", left)
    for arm, m in manifests.items():
        print(f"Starting {arm} native RT at N={m['dimension']}", flush=True)
        dest = rt / arm
        path = rt / "inputs" / arm / "input.bin"
        if replay.digest(path) != m["input_sha256"]:
            raise ValueError("Changed native input")
        state, timing = runner._launch(exe, path, dest, workers)
        if any(
            timing["physical_controls"][k] != m[k]
            for k in ("blackbody_temperature_K", "clumping_factor")
        ):
            raise ValueError("C²-Ray did not use the requested physical controls")
        checks = _check_rt(state, m, stock[arm][0])
        transport = state["transport_diagnostics"]
        if len(transport["steps"]) != m["step_count"]:
            raise ValueError("Incomplete transport counter history")
        runner._write_json(dest / "steps.json", checks["history"])
        runner._write_json(dest / "transport.json", transport)
        summary = {
            "seconds": timing["seconds"],
            "timing": timing,
            "ledger": _ledger(transport),
            "residuals": _residuals(transport),
            "input_manifest_sha256": replay.digest(
                path.with_name("input_manifest.json")
            ),
            "native_output_sha256": replay.digest(dest / "native_output.bin"),
            "input_sha256": m["input_sha256"],
        }
        runner._write_json(dest / "summary.json", summary)
        run["arms"][arm] = summary
        print(f"Finished {arm} in {timing['seconds']:.1f} s", flush=True)
        del state
    runner._write_json(rt / "summary.json", dict(run, complete=True))


def _responses(history):
    index = {(r["solver"], r["arm"], r["z"]): r for r in history}
    for z in panel.EPOCHS:
        row = {"z": z}
        for solver in compare.SOLVERS:
            a, b = (index[solver, arm, z] for arm in panel.ARMS)
            for k in ("xHI_volume", "xHI_mass"):
                row[f"{solver}_{k}_rising_minus_falling_pp"] = 100 * (b[k] - a[k])
            row[f"{solver}_global_rising_minus_falling_mK"] = (
                b["global_mK"] - a["global_mK"]
            )
        yield row


def report(*, es, rt, output, rays=32768):
    from .c2ray_es_plots import plot_all

    es, rt, output = map(Path, (es, rt, output))
    info, stock = _load(es)
    run = _read(rt / "summary.json")
    if (
        not run["complete"]
        or run["es_manifest_sha256"] != replay.digest(es / "manifest.json")
        or run["geometry"] != info["geometry"]
        or run["ic_sha256"] != info["ic_sha256"]
        or run["c2ray_commit"] != build.UPSTREAM_COMMIT
    ):
        raise ValueError("Unrelated or incomplete RT run")
    groups = {}
    for arm, (history, x) in stock.items():
        summary = run["arms"][arm]
        binary = rt / arm / "native_output.bin"
        path = rt / "inputs" / arm / "input_manifest.json"
        if (
            replay.digest(binary) != summary["native_output_sha256"]
            or replay.digest(path) != summary["input_manifest_sha256"]
        ):
            raise ValueError(f"Changed RT files for {arm}")
        m = _read(path)
        state = build.read_output(binary)
        _check_rt(state, m, history)
        groups[arm, "ES"] = {
            "z": history.redshifts,
            "capacity": history.capacity,
            "xHI": x,
            "neutral": x * history.capacity,
        }
        groups[arm, "RT"] = dict(
            z=history.redshifts,
            capacity=history.capacity,
            xHI=1.0 - state["fields"]["xHII"],
            metadata=m,
            **{
                key: np.array([s[key] for s in state["steps"]])
                for key in ("dt_seconds", "native_totrec", "native_recomions")
            },
        )
    output.mkdir(parents=True, exist_ok=False)
    results = compare.measure(groups, output, rays, SEED, equal_grid=True)
    compare._write(output / "response.csv", list(_responses(results[0])))
    plot_all(output, *results, seed=SEED, equal_grid=True)
    n = info["geometry"]["dimension"]
    summary = {
        "complete": True,
        "seed": SEED,
        "epochs": len(panel.EPOCHS),
        "revision": os.getenv("PC_C2RAY_REVISION"),
        "rt_revision": run["revision"],
        "initial_density_sha256": info["ic_sha256"],
        "es_manifest_sha256": run["es_manifest_sha256"],
        "native_ES_dimension": n,
        "native_RT_dimension": n,
        "box_cMpc": compare.BOX,
        "cell_cMpc": compare.BOX / n,
        "IC_dimension": info["geometry"]["highres_dimension"],
        "density": run["density"],
        "state_update": run["state_update"],
        "es_recombination": "disabled",
        "rt_chemistry": "native H+He with recombination",
        "rt_clumping_factor": 1.0,
        "blackbody_temperature_K": 50000.0,
        "saturated_spin_temperature": True,
        "redshift_space_distortions": False,
        "rays_per_phase": rays,
        "matched": results[1],
        "unmatched": _read(output / "unmatched.json"),
        "ledger_tolerance": LEDGER_TOL,
        "rt_ledger_passed": all(a["ledger"]["passed"] for a in run["arms"].values()),
        "rt": {
            a: {
                k: v[k]
                for k in ("seconds", "ledger", "residuals", "native_output_sha256")
            }
            for a, v in run["arms"].items()
        },
    }
    runner._write_json(output / "summary.json", summary)
    print("Finished comparison", output / "comparison.pdf", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--es", type=Path, required=True)
    parser.add_argument("--rt", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--upstream", type=Path)
    mode.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.upstream:
        simulate(es=args.es, rt=args.rt, upstream=args.upstream)
    else:
        report(es=args.es, rt=args.rt, output=args.output)
