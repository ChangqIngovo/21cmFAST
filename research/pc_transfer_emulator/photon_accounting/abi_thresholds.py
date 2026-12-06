"""Run a matched-yield perturbation scan through the production C ABI.

For the Python-wrapper controls and storage layout used by PBS see threshold_scan.
This version regenerates an initial condition and evolved density once per seed.
Every sampled source is computed by native ComputeEmissivityFields with a new
POP2_ION, then passed to both native C ionisation modes and the periodic solver.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from tools.validate_lagrangian_slope import Native, SLOPES, SRC, TEMPLATE, ROOT, check, sha
from . import conservative
from .threshold_scan import scalar_at_saturation, scan, total


def summarize(cell, saturation):
    if cell["status"] != "bracketed":
        return {"status": cell["status"], "saturation": saturation}
    s0, s1 = cell["steps"][0], cell["steps"][-1]
    summary = dict(status=cell["status"], selected_cell=cell["selected_cell"],
                   stock_xHI_level=cell["stock_xHI_level"], bisections=len(cell["steps"])-1,
                   coarse_photons_per_H=s0["delta_emitted_per_H"],
                   finest_photons_per_H=s1["delta_emitted_per_H"],
                   yield_factor_left=s1["yield_factor_left"], yield_factor_right=s1["yield_factor_right"])
    depth = len(cell["steps"]) - 1
    summary["refinements"] = []
    for level in sorted({min(10, depth), min(13, depth), depth}):
        step = cell["steps"][level]
        summary["refinements"].append({
            "bisections": level, "delta_photons_per_H": step["delta_emitted_per_H"],
            "methods": {method: {key: values[key] for key in
                        ("delta_ions_over_delta_source", "delta_ionized_selected_cell", "max_abs_cell_delta")}
                        for method, values in step["methods"].items()},
        })
    for model in s0["methods"]:
        final = s1["methods"][model]
        summary[model] = dict(**cell["response"][model],
                              finest_ionized_mass_per_H=final["delta_ionized_mass_per_H"],
                              finest_count_slope=final["delta_ions_over_delta_source"],
                              finest_max_abs_cell_change=final["max_abs_cell_delta"],
                              finest_mean_abs_cell_change=final["mean_abs_cell_delta"],
                              saturation_left_count_slope=saturation["left"]["methods"][model]["delta_ions_over_delta_source"],
                              saturation_right_count_slope=saturation["right"]["methods"][model]["delta_ions_over_delta_source"])
    return summary


def run(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    abi = Native(args.shared_library, args.grid, args.headers, args.template, args.tables)
    report = dict(box_cMpc=256., dimension=args.grid, hires=3*args.grid, z=args.z,
                  native_library_sha256=sha(args.shared_library), native_template_sha256=sha(args.template),
                  threads=1, results=[])
    for seed in args.seeds:
        ic, initial = abi.box("InitialConditions", True)
        check(abi.c.ComputeInitialConditions(seed, ic), "ComputeInitialConditions")
        density, evolved = abi.box("PerturbedField", True)
        check(abi.c.ComputePerturbedField(args.z, ic, density), "ComputePerturbedField")
        cap = 1. + evolved["density"].astype(float)
        atoms = total(cap)
        _, flat = abi.source(ic, density, args.z, 0., 5000.)
        target = total(flat["n_ion"])
        for name in ("falling", "rising"):
            slope = SLOPES[name]
            _, orig = abi.source(ic, density, args.z, slope, 5000.)
            orig_source = orig["n_ion"].astype(np.float64)
            pivot = 5000. * target / total(orig_source)
            evaluated = {}
            max_shape = 0.
            max_ledger = 0.
            max_field_count_error = 0.

            def forward(factor):
                nonlocal max_shape, max_ledger, max_field_count_error
                if factor in evaluated:
                    return evaluated[factor]
                val, fields = abi.pair(ic, density, cap, args.z, slope, pivot*factor, None)
                expected = (pivot * factor / 5000.) * orig_source
                shape = total(np.abs(fields["s"] - expected)) / total(expected)
                if shape > 1e-5:
                    raise ValueError(f"Source shape changed: relative L1={shape}")
                max_shape = max(max_shape, shape)
                max_ledger = max(max_ledger, val["relative_ledger"])
                max_field_count_error = max(max_field_count_error, abs(1.-val["global_mass"]-min(1.,val["emitted_per_atom"])))
                other, _ = conservative.solve(fields["s"], cap, box_len=256., threads=1)
                evaluated[factor] = dict(factor=factor, c=cap, emitted_per_H=val["emitted_per_atom"],
                                         fields={"stock_ES": fields["x"], "global_budget_ES": fields["corrected"],
                                                 "periodic": other})
                return evaluated[factor]

            cell = scan(forward, depth=args.depth)
            sat = scalar_at_saturation(forward, atoms/target)
            diagnostics = summarize(cell, sat)
            if args.full:
                diagnostics["full_steps"] = cell
                diagnostics["saturation"] = sat
            row = dict(seed=seed, slope=name, matched_pop2_ion=pivot, original_mean_photons_per_H=total(orig_source)/atoms,
                       fid_flat_photons_per_H=target/atoms, matched_pivot_rel_error=abs(forward(1.)["emitted_per_H"]/(target/atoms)-1.),
                       evaluations=len(evaluated), max_shape_relative_L1=max_shape,
                       max_abs_global_accounting_residual_per_emitted=max_ledger,
                       max_abs_global_ionized_mass_error_per_H=max_field_count_error,
                       initial_density_sha256=hashlib.sha256(initial["hires_density"]).hexdigest(),
                       evolved_capacity_sha256=hashlib.sha256(cap).hexdigest(), **diagnostics)
            if row["matched_pivot_rel_error"] > 1.e-6:
                raise ValueError("Matched-yield pivot differs from the fid_flat budget")
            report["results"].append(row)
            print(f"Seed {seed} {name}: {cell['status']} ({len(evaluated)} native yields)", flush=True)
    with NamedTemporaryFile("w", dir=args.output.parent, delete=False) as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
        name = f.name
    Path(name).replace(args.output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--shared-library", required=True, type=Path)
    cli.add_argument("--headers", type=Path, default=SRC)
    cli.add_argument("--tables", type=Path, default=ROOT/"src/py21cmfast/_data")
    cli.add_argument("--template", type=Path, default=TEMPLATE)
    cli.add_argument("--grid", type=int, choices=(4, 8, 16, 32), default=32)
    cli.add_argument("--z", type=float, default=7.5)
    cli.add_argument("--seeds", type=int, nargs="+", default=[107031,107097,107137])
    cli.add_argument("--depth", type=int, default=16)
    cli.add_argument("--full", action="store_true")
    cli.add_argument("--output", required=True, type=Path)
    run(cli.parse_args())
