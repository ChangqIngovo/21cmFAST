"""Validate the archived native 24³ teacher without changing its physics."""

from __future__ import annotations

import argparse
import fcntl
import math
import os
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

from research.c2ray_teacher import build, runner
from research.pc_transfer_emulator.native_replay import replay

from . import c2ray_equal as equal
from . import c2ray_inputs as inputs
from . import island_validation_data as panel
from .c2ray_density_budget import density_budget
from .c2ray_grid_checks import project
from .c2ray_matched import LEDGER_TOL, _ledger
from .c2ray_source_audit import source_audit

RATIO = "sed_transport_photons_over_nominal"
TABLE = "sed_table_photons_over_nominal"
CONTROLS = {
    "rate": {"validation": "rate"},
    "clump2": {"clumping": 2.0},
    "mesh16": {"dimension": 16},
    "mesh32": {"dimension": 32},
    "time2": {"validation": "time", "substeps": 2},
    "time4": {"validation": "time", "substeps": 4},
}
TASKS = {
    name + ("-" + arm if arm else ""): (name, (arm,) if arm else panel.ARMS)
    for name in CONTROLS
    for arm in (panel.ARMS if name in ("mesh32", "time4") else (None,))
}


@contextmanager
def _lock(root):
    with (root / ".checks.lock").open("a") as f:
        fcntl.lockf(f, fcntl.LOCK_EX)
        yield


def _verify(path, expected):
    if replay.digest(path) != expected:
        raise ValueError(f"Changed file {path}")


def photon_budget(transport, manifest):
    """Keep the legacy dual gate and quantify cancellation of signed errors."""
    ledger = _ledger(transport)
    residuals = equal._residuals(transport)
    rows = []
    for step, record in zip(manifest["steps"], transport["steps"], strict=True):
        raw = record["nominal_emitted_photons"]
        active = record["transported_emitted_photons"]
        if not math.isclose(raw, step["emitted_photons"], rel_tol=2e-12):
            raise ValueError("Source and transport clocks or budgets differ")
        rows.append(
            {
                "step": record["step"],
                "z": step["redshift_end"],
                "nominal": raw,
                "active": active,
                "primary": record["primary_absorptions"],
                "outflow": record["boundary_outflow_photons"],
                "lls": record["lls_loss_photons"],
                "secondary_excluded": record["secondary_ionizations"],
                "unbalanced_photons": record["photon_accounted"] - active,
                "nominal_residual": record["photon_residual_over_nominal_emitted"],
                "active_residual": record["photon_residual_over_transported_emitted"],
            }
        )
    emitted = math.fsum(r["active"] for r in rows)
    peak = rows[residuals["transported"]["peak_step"] - 1]
    return {
        "ledger": ledger,
        "residuals": residuals,
        "absolute_imbalance_over_active": math.fsum(
            abs(r["unbalanced_photons"]) for r in rows
        )
        / emitted,
        "peak_active_step": peak,
        "steps": rows,
    }


def _record(dest, state, manifest, history, timing):
    """Apply identical checks to the reference and every experimental control."""
    equal._check_rt(state, manifest, history)
    for key in ("blackbody_temperature_K", "clumping_factor"):
        if timing["physical_controls"][key] != manifest[key]:
            raise ValueError(f"Solver used different {key}")
    photons = photon_budget(state["transport_diagnostics"], manifest)
    density_report = density_budget(state, manifest)
    runner._write_json(dest / "density.json", density_report)
    temporary = dest / "photons.tmp"
    temporary.unlink(missing_ok=True)
    equal.compare._write(temporary, photons.pop("steps"))
    temporary.replace(dest / "photons.csv")
    rows = []
    keep = [i for i, step in enumerate(manifest["steps"]) if step["endpoint"]]
    fields = state["fields"]
    xhi = 1.0 - fields["xHII"][keep]
    temperature = fields["temperature_K"][keep]
    start = 0
    cumulative = 0.0
    for j, index in enumerate(keep):
        interval = state["steps"][start : index + 1]
        start = index + 1
        recombinations = math.fsum(s["native_totrec"] for s in interval)
        cumulative += recombinations / manifest["initial_total_nuclei"]
        gas = history.capacity[j]
        ions = gas * (1.0 - xhi[j])
        # A coarse-graining diagnostic on resolved cells only. Neither a
        # sub-cell model nor an extra factor applied to the chemistry.
        coarse = project(ions, len(gas) // 2)
        coarse_square = float(np.mean(coarse**2))
        rows.append(
            {
                "z": float(history.redshifts[j]),
                "volume": float(xhi[j].mean()),
                "mass": float(np.average(xhi[j], weights=history.capacity[j])),
                "mean_T_K": float(temperature[j].mean()),
                "resolved_C_gas": equal.compare._clumping(gas),
                "resolved_C_HII": equal.compare._clumping(ions),
                "HII_second_moment_over_coarsened": float(np.mean(ions**2))
                / coarse_square
                if coarse_square
                else None,
                "native_totrec": recombinations,
                "native_cumulative_totrec_per_nucleus": cumulative,
            }
        )
    path = dest / "endpoints.npz"
    np.savez(path, xHI=xhi, capacity=history.capacity, temperature_K=temperature)
    return {
        "endpoints_sha256": replay.digest(path),
        "history": rows,
        "photons": photons,
        "density": density_report["summary"],
        "timing": timing,
        "input_sha256": manifest["input_sha256"],
        "dimension": manifest["dimension"],
        "steps": manifest["step_count"],
        "clumping_factor": manifest["clumping_factor"],
        "total_nominal_photons": manifest["total_emitted_photons"],
    }


def _reference(original, stock, run, output):
    rt = original / "rt"
    for arm, (history, _) in stock.items():
        archive = run["arms"][arm]
        timing = archive["timing"]
        folder = rt / arm
        path = rt / "inputs" / arm / "input.bin"
        manifest_path = path.with_name("input_manifest.json")
        _verify(manifest_path, archive["input_manifest_sha256"])
        manifest = equal._read(manifest_path)
        _verify(path, archive["input_sha256"])
        binary = folder / "native_output.bin"
        _verify(binary, archive["native_output_sha256"])
        if (
            manifest["input_sha256"] != archive["input_sha256"]
            or manifest["dimension"] != 24
            or manifest["box_len_cMpc"] != equal.compare.BOX
            or manifest["transport"] != "native"
            or manifest["mode"] != "matched"
            or manifest["substeps"] != 1
            or not manifest["evolving_density"]
            or manifest["blackbody_temperature_K"] != 50000
            or manifest["clumping_factor"] != 1
        ):
            raise ValueError("Not the native 24³ teacher configuration")
        diag = folder / "native_diagnostics"
        init = runner._native_initialization(
            folder / "native.log", diag / "native_initialization.json"
        )
        if any(init[k] != timing[k] for k in (TABLE, RATIO)) or any(
            init[k] != manifest[k]
            for k in ("blackbody_temperature_K", "clumping_factor")
        ):
            raise ValueError("Native initialization differs from archive")
        state = build.read_output(binary)
        state["transport_diagnostics"] = runner.read_transport_diagnostics(
            diag / "transport_diagnostics.jsonl",
            state,
            init[TABLE],
            active_spectral_ratio=init[RATIO],
        )
        dest = output / "base" / arm
        dest.mkdir(parents=True, exist_ok=True)
        sources = source_audit(path, manifest, history)
        runner._write_json(dest / "source_history.json", sources)
        result = _record(dest, state, manifest, history, timing)
        if (
            result["photons"]["ledger"] != archive["ledger"]
            or result["photons"]["residuals"] != archive["residuals"]
        ):
            raise ValueError("Recomputed counts disagree with the archived ledger")
        result.update(
            source=sources["summary"],
            native_output_sha256=archive["native_output_sha256"],
        )
        runner._write_json(dest / "summary.json", result)


def _control(history, folder, base, case):
    options = CONTROLS[case].copy()
    n = options.pop("dimension", 24)
    if n != 24:
        history = replace(
            history,
            sources=project(history.sources, n),
            capacity=project(history.capacity, n),
        )
    path = folder / "input.bin"
    m = inputs.prepare(
        history,
        path,
        mode="matched",
        box_len=equal.compare.BOX,
        evolving=True,
        **options,
    )
    if any(
        m[k] != base[k]
        for k in (
            "initial",
            "cosmology",
            "helium_number_fraction",
            "blackbody_temperature_K",
            "t_STAR",
        )
    ):
        raise ValueError("Physics changed between control and reference")
    factor = m["substeps"]
    for i, ref in enumerate(base["steps"]):
        group = m["steps"][i * factor : (i + 1) * factor]
        if (
            len(group) != factor
            or group[-1]["redshift_end"] != ref["redshift_end"]
            or not math.isclose(
                sum(s["dt_seconds"] for s in group), ref["dt_seconds"], rel_tol=2e-12
            )
            or any(
                not math.isclose(s["total_nuclei"], ref["total_nuclei"], rel_tol=2e-12)
                for s in group
            )
        ):
            raise ValueError("Gas inventory or interval clock changed")
        if case == "rate" and i:
            continue
        if not math.isclose(
            sum(s["emitted_photons"] for s in group),
            ref["emitted_photons"],
            rel_tol=2e-12,
        ) or (
            n == 24
            and any(
                s["source_rates_sha256"] != ref["source_rates_sha256"] for s in group
            )
        ):
            raise ValueError("Unexpected change in source rate or photon budget")
    runner._write_json(folder / "input_manifest.json", m)
    return history, m


def run(*, original, output, task, upstream=None):
    from .c2ray_checks_report import collect

    original, output = Path(original).resolve(), Path(output).resolve()
    if output == original or original in output.parents:
        raise ValueError("Keep the reference directory read-only")
    if task != "audit" and (task not in TASKS or upstream is None):
        raise ValueError("Unknown control or missing upstream tree")
    info, stock = equal._load(original / "es")
    summary = original / "rt/summary.json"
    run_info = equal._read(summary)
    if (
        not run_info["complete"]
        or run_info["geometry"] != info["geometry"]
        or info["geometry"]["dimension"] != 24
        or run_info["transport"] != "native"
        or run_info["seed"] != info["seed"]
        or run_info["ic_sha256"] != info["ic_sha256"]
        or run_info["es_manifest_sha256"]
        != replay.digest(original / "es/manifest.json")
        or run_info["c2ray_commit"] != build.UPSTREAM_COMMIT
        or run_info["revision"] != info["revision"]
    ):
        raise ValueError("Unrelated native reference")
    identity = {
        "original": str(original),
        "reference_revision": run_info["revision"],
        "revision": os.getenv("PC_C2RAY_REVISION"),
        "reference_sha256": replay.digest(summary),
        "seed": info["seed"],
        "ic_sha256": info["ic_sha256"],
        "geometry": info["geometry"],
        "epochs": len(panel.EPOCHS),
        "upstream_commit": build.UPSTREAM_COMMIT,
        "ledger_tolerance": LEDGER_TOL,
        "audit_only": task == "audit",
    }
    output.mkdir(parents=True, exist_ok=True)
    with _lock(output):
        marker = output / "reference.json"
        if marker.exists():
            if equal._read(marker) != identity:
                raise ValueError("Cannot mix campaigns")
        else:
            _reference(original, stock, run_info, output)
            runner._write_json(marker, identity)
        collect(output, identity)
    if task == "audit":
        return
    case, arms = TASKS[task]
    executable = None
    for arm in arms:
        dest = output / case / arm
        dest.mkdir(parents=True, exist_ok=False)
        base = original / "rt" / "inputs" / arm / "input_manifest.json"
        archived = run_info["arms"][arm]
        _verify(base, archived["input_manifest_sha256"])
        history, manifest = _control(stock[arm][0], dest, equal._read(base), case)
        if case == "rate":
            audit = equal._read(output / "base" / arm / "source_history.json")
            for step, source in zip(
                manifest["steps"][1:], audit["steps"][1:], strict=True
            ):
                if not math.isclose(
                    step["emitted_photons"], source["sfr_photons"], rel_tol=2e-12
                ):
                    raise ValueError(
                        "Rate control disagrees with the independent SFR integral"
                    )
        if executable is None:
            executable = runner._build(
                Path(upstream), output / ("build_" + task), manifest
            )
        path = dest / "input.bin"
        _verify(path, manifest["input_sha256"])
        print(f"Running {case} {arm} on the original native solver", flush=True)
        state, timing = runner._launch(executable, path, dest / arm, 32)
        if any(timing[k] != archived["timing"][k] for k in (TABLE, RATIO)):
            raise ValueError("Spectral tables differ from the original")
        result = _record(dest, state, manifest, history, timing)
        result["native_output_sha256"] = replay.digest(dest / arm / "native_output.bin")
        runner._write_json(dest / "transport.json", state["transport_diagnostics"])
        with _lock(output):
            runner._write_json(dest / "summary.json", result)
            collect(output, identity)
        print(f"Finished {case} {arm}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=["audit", *TASKS], required=True)
    parser.add_argument("--upstream", type=Path)
    run(**vars(parser.parse_args()))
