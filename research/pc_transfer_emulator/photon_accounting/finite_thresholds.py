"""Replay native yield brackets through the finite transport teacher and opacity emulator.

The probe is a step in POP2_ION with source shape, IC, redshift and slope fixed.
For each model check its own reservoir against its delivered field. The finite
geometry allows escaping photons, so d(ions)/d(source) need not equal one.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.validate_lagrangian_slope import Native, SLOPES, SRC, TEMPLATE, ROOT, check, sha
from research.pc_analytic.packed_reference import solve as solve_reference
from .threshold_scan import total


def solver_manifest(include_learned):
    from research.pc_analytic import packed_reference

    root = Path(packed_reference.__file__).parents[2]
    paths = [
        "research/pc_analytic/packed_reference.py", "research/pc_analytic/packed_reference.cpp",
        "research/pc_analytic/transport_kernel.cpp", "research/pc_analytic/solver.py",
        "research/pc_matched/rt.py",
    ]
    if include_learned:
        paths += [
            "research/pc_analytic/sparse_reference.cpp", "research/pc_analytic/packed_saturated.cpp",
            "research/pc_transfer_emulator/opacity_network/hybrid.py",
            "research/pc_transfer_emulator/opacity_network/run.py",
            "research/pc_transfer_emulator/opacity_network/hybrid.cpp",
            "research/pc_transfer_emulator/opacity_network/packed.cpp",
            "research/pc_transfer_emulator/causal_opaque/packed.py",
            "research/pc_transfer_emulator/source_limited.py",
            "research/pc_transfer_emulator/photon_accounting/finite_learned.py",
        ]
    return {rel: sha(root/rel) for rel in paths}


def endpoints(row, depth):
    """A parent bracket in the original nine-point uniform native scan."""
    if depth == row["bisections"]:
        return row["yield_factor_left"], row["yield_factor_right"]
    width = .05 / 2**depth
    mid = .5 * (row["yield_factor_left"] + row["yield_factor_right"])
    lo = .8 + width * np.floor((mid - .8) / width)
    return lo, lo + width


def photon_inventory(field, capacity, emitted, reservoir):
    absorbed = total(capacity * (1.-field.astype(np.float64)))
    ledger = abs(emitted - absorbed - reservoir) / emitted
    if ledger > 1.e-9 or reservoir < 0 or not np.isfinite(ledger):
        raise ValueError("Finite-transport output failed its photon inventory")
    return dict(emitted=emitted, absorbed=absorbed, reservoir=reservoir, relative_ledger=ledger)


def response(a, b, method, index):
    x, ar = a[method]
    y, br = b[method]
    dsource = br["emitted"] - ar["emitted"]
    dx = x.astype(float) - y
    return dict(count_slope=(br["absorbed"]-ar["absorbed"])/dsource,
                reservoir_slope=(br["reservoir"]-ar["reservoir"])/dsource,
                selected_cell_delta=float(dx[index]), max_any_cell_delta=float(np.max(np.abs(dx))),
                mean_abs_cell_delta=float(np.mean(np.abs(dx))),
                max_relative_ledger=max(ar["relative_ledger"], br["relative_ledger"]))


def run(args):
    archive = json.loads(args.brackets.read_text())
    native = Native(args.shared_library, archive["dimension"], args.headers, args.template, args.tables)
    if (sha(args.shared_library) != archive["native_library_sha256"]
            or sha(args.template) != archive["native_template_sha256"]):
        raise ValueError("Use the native build and settings that generated the input brackets")
    box, z = archive["box_cMpc"], archive["z"]
    report = dict(source_brackets_sha256=sha(args.brackets), box_cMpc=box, grid=archive["dimension"],
                  z=z, model_sha256=None, threads=args.threads, native_library_sha256=sha(args.shared_library),
                  frozen_input_sha256=sha(args.template), solver_files_sha256=solver_manifest(args.model is not None),
                  xHI_readout="1 - absorbed / capacity, float64, cell by cell before any global projection",
                  measurements=[])
    if args.model is not None:
        from .finite_learned import solve_frozen
        report["model_sha256"] = sha(args.model)
        if args.expected_sha256 is None or report["model_sha256"] != args.expected_sha256:
            raise ValueError("Supply the expected sha256 of the chosen frozen opacity model")
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    by_seed = sorted({r["seed"] for r in archive["results"]})
    for seed in by_seed:
        ic, initial = native.box("InitialConditions", True)
        check(native.c.ComputeInitialConditions(seed, ic), "ComputeInitialConditions")
        density, evolved = native.box("PerturbedField", True)
        check(native.c.ComputePerturbedField(z, ic, density), "ComputePerturbedField")
        cap = 1. + evolved["density"].astype(float)
        atoms = total(cap)
        for row in (r for r in archive["results"] if r["seed"] == seed):
            if (hashlib.sha256(initial["hires_density"]).hexdigest() != row["initial_density_sha256"]
                    or hashlib.sha256(cap).hexdigest() != row["evolved_capacity_sha256"]):
                raise ValueError("Threshold replay changed the initial or evolved density")
            selected = tuple(row["selected_cell"])
            alpha = SLOPES[row["slope"]]
            for checkpoint in row["refinements"]:
                depth = checkpoint["bisections"]
                if depth not in args.depths:
                    continue
                pair = []
                for factor in endpoints(row, depth):
                    _, f = native.pair(ic, density, cap, z, alpha, row["matched_pop2_ion"] * factor, None)
                    source = f["s"]
                    emitted = total(source)
                    # Cache teacher work only. Include source, capacity, geometry, and dependencies
                    # so copying an old cache into a changed checkout cannot alter the experiment.
                    from research.pc_analytic import packed_reference
                    impl = Path(packed_reference.__file__)
                    key = hashlib.sha256(source).hexdigest() + hashlib.sha256(cap).hexdigest()
                    files = [impl, impl.with_suffix(".cpp"), impl.with_name("transport_kernel.cpp")]
                    key += json.dumps([box, z, args.threads, *map(sha, files)])
                    cache = args.cache / (hashlib.sha256(key.encode()).hexdigest()+".npz")
                    if cache.exists():
                        with np.load(cache, allow_pickle=False) as cached:
                            truth, ledger = cached["x"], json.loads(str(cached["audit"]))
                    else:
                        truth, ledger = solve_reference(source, cap, box_len=box, redshift=z, threads=args.threads)
                        from tempfile import NamedTemporaryFile
                        with NamedTemporaryFile(dir=args.cache, delete=False) as stage:
                            np.savez(stage, x=truth, audit=json.dumps(ledger))
                        Path(stage.name).replace(cache)
                    ref = photon_inventory(truth, cap, emitted, ledger["escaped_photons"]+ledger["unresolved_photons"])
                    item = dict(finite_PC=(truth, ref), stock=float(f["x"][selected]))
                    if args.model is not None:
                        learned, audit = solve_frozen(source, cap, box_len=box, redshift=z, threads=args.threads,
                                                     model_path=args.model, expected_sha256=args.expected_sha256)
                        item["finite_learned"] = learned, photon_inventory(learned, cap, emitted, audit["escaped"] + audit["unprocessed"])
                    pair.append(item)
                a, b = pair
                dsource = (b["finite_PC"][1]["emitted"]-a["finite_PC"][1]["emitted"])/atoms
                if (abs(dsource-checkpoint["delta_photons_per_H"]) > 1.e-12
                        or abs(a["stock"]-b["stock"]-checkpoint["methods"]["stock_ES"]["delta_ionized_selected_cell"]) > 1.e-7):
                    raise ValueError("Native regeneration no longer brackets the identical stock jump")
                record = dict(seed=seed, slope=row["slope"], depth=depth, delta_source_per_H=dsource,
                              finite_PC=response(a,b,"finite_PC",selected), stock_selected_delta=a["stock"]-b["stock"])
                if args.model is not None:
                    record["finite_learned"] = response(a,b,"finite_learned",selected)
                    record["max_endpoint_MAE"] = max(float(np.mean(np.abs(q["finite_PC"][0]-q["finite_learned"][0]))) for q in pair)
                    record["max_error_in_cell_response"] = float(np.max(np.abs(
                        (a["finite_PC"][0]-b["finite_PC"][0])-(a["finite_learned"][0]-b["finite_learned"][0]))))
                if any(abs(record[m]["count_slope"] + record[m]["reservoir_slope"]-1.) > 1.e-4
                       for m in ("finite_PC","finite_learned") if m in record):
                    raise ValueError("Differential finite photon inventory does not close")
                print(f"Verified seed={seed} {row['slope']} depth={depth}", flush=True)
                report["measurements"].append(record)
    if len(report["measurements"]) != len(archive["results"]) * len(set(args.depths)):
        raise ValueError("Some requested brackets or depths are unavailable")
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--brackets", type=Path, default=Path(__file__).with_name("observed_threshold_scan.json"))
    cli.add_argument("--shared-library", required=True, type=Path)
    cli.add_argument("--headers", type=Path, default=SRC)
    cli.add_argument("--tables", type=Path, default=ROOT/"src/py21cmfast/_data")
    cli.add_argument("--template", type=Path, default=TEMPLATE)
    cli.add_argument("--depths", type=int, nargs="+", default=[10,16])
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--expected-sha256")
    cli.add_argument("--cache", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    run(cli.parse_args())
