"""Compare regenerated closed ES and archived finite 128³ spectra at equal neutral volume."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.budget_match.spectra import spectra
from research.pc_transfer_emulator.fesc_validation.protocol import SEEDS, redshifts
from research.pc_transfer_emulator.validated.run import write
from tools.validate_lagrangian_slope import (
    ROOT,
    SLOPES,
    SRC,
    TEMPLATE,
    Native,
    check,
    sha,
)

from .campaign import TARGETS
from .continuous_history import interpolate_power, save_csv, summarize_shell_ratios
from .continuous_history_native import BUDGETS, initial_conditions

PUBLISHED = BUDGETS.with_name("matched_power.csv")
SLOPE_CASES = [
    f"{arm}_{slope}"
    for arm in ("original", "matched")
    for slope in ("falling", "rising")
]


def bracket(history, target):
    """Require exactly one crossing across the entire measured history, including exact endpoints."""
    z = sorted(history, reverse=True)
    found = [(t, t, 0.0) for t in z if history[t] == target]
    for a, b in zip(z, z[1:]):
        lo, hi = history[a], history[b]
        if min(lo, hi) < target < max(lo, hi):
            found.append((a, b, (target - lo) / (hi - lo)))
    if len(found) != 1:
        raise ValueError(
            f"Expected one crossing of {target} in full history, found {len(found)}"
        )
    return found[0]


def source_records(root, seed):
    records, identities = {}, set()
    for z in redshifts():
        packet = json.loads((root / f"seed{seed}" / f"z{z:g}.json").read_text())
        identity = packet["identity"].copy()
        if identity.pop("z") != z or identity["seed"] != seed:
            raise ValueError("Wrong redshift or seed in closed-ES history")
        identities.add(json.dumps(identity, sort_keys=True))
        for row in packet["cases"]:
            if row["case"] in SLOPE_CASES:
                records[row["case"], z] = dict(
                    **row, capacity_sha256=packet["capacity_sha256"]
                )
    if len(records) != 4 * len(redshifts()) or len(identities) != 1:
        raise ValueError("Incomplete or mixed closed-ES histories")
    identity = json.loads(identities.pop())
    if identity["template_sha256"] != sha(TEMPLATE) or identity[
        "budgets_sha256"
    ] != sha(BUDGETS):
        raise ValueError("Source template/budgets changed")
    return records, identity


def selected_brackets(records):
    return {
        (case, target): bracket(
            {z: records[case, z]["xV"] for z in redshifts()}, target
        )
        for case in SLOPE_CASES
        for target in TARGETS
    }


def measure(args):
    seed = args.seed
    records, identity = source_records(args.history, seed)
    if identity["library_sha256"] != sha(args.library):
        raise ValueError("Different native library from the scalar sweep")
    needed = defaultdict(set)
    for (case, _), (first, last, _) in selected_brackets(records).items():
        needed[first].add(case)
        needed[last].add(case)
    params = Native(args.library, 128, SRC, TEMPLATE, ROOT / "src/py21cmfast/_data")
    ic, arrays = initial_conditions(params, seed, args.initial_cache)
    if hashlib.sha256(arrays["hires_density"]).hexdigest() != identity["IC_sha256"]:
        raise ValueError("Initial phases differ from measured scalar histories")
    with BUDGETS.open() as handle:
        budget = {
            (r["case"], float(r["z"])): r
            for r in csv.DictReader(handle)
            if int(r["seed"]) == seed
        }
    baseline = json.loads(TEMPLATE.read_text())["astro_params"]["POP2_ION"]
    for z, cases in sorted(needed.items(), reverse=True):
        dest = args.work / f"seed{seed}" / f"z{z:g}.json"
        headers = dict(**identity, z=z)
        if dest.exists():
            cached = json.loads(dest.read_text())
            if cached["identity"] != headers or set(cached["cases"]) != cases:
                raise ValueError(f"Inconsistent endpoint cache at {dest}")
            continue
        density, da = params.box("PerturbedField", True)
        check(params.c.ComputePerturbedField(z, ic, density), "ComputePerturbedField")
        c = 1 + da["density"].astype(np.float64)
        cap_sha = hashlib.sha256(c).hexdigest()
        results = {}
        for case in sorted(cases):
            row = records[case, z]
            if not row["archive_control_pass"] or row["capacity_sha256"] != cap_sha:
                raise ValueError(
                    f"Failed scalar controls or density hash at {seed}/{case}/{z}"
                )
            arm, slope = case.split("_")
            yield_factor = (
                float(budget[case, z]["yield_factor"]) if arm == "matched" else 1.0
            )
            source, sa = params.source(
                ic, density, z, SLOPES[slope], baseline * yield_factor
            )
            if hashlib.sha256(sa["n_ion"]).hexdigest() != row["source_sha256"]:
                raise ValueError(
                    "Regenerated spectral endpoint has a different source grid"
                )
            _, x = params.ionize(ic, density, source, z, 5)
            p = spectra(x, c, 256.0)
            mean_b = float(np.mean(c * x))
            if (
                abs(p["xhi_volume"] - row["xV"]) > 1e-12
                or abs(mean_b / c.mean() - row["xM"]) > 1e-12
            ):
                raise ValueError(
                    "Regenerated spectral endpoint disagrees with scalar history"
                )
            results[case] = dict(
                **p,
                mean_B=mean_b,
                source_sha256=row["source_sha256"],
                capacity_sha256=cap_sha,
            )
        write(dest, dict(identity=headers, cases=results))
        print(
            f"seed {seed} z={z:g}: {len(cases)} measured target endpoints", flush=True
        )


def summarize(args):
    with BUDGETS.open() as stream:
        budget = {
            (int(r["seed"]), r["case"], float(r["z"])): r
            for r in csv.DictReader(stream)
        }
    published = defaultdict(list)
    with PUBLISHED.open() as stream:
        for r in csv.DictReader(stream):
            published[int(r["seed"]), r["arm"], float(r["target_xhi"])].append(r)
    rows, provenance = [], []
    for seed in SEEDS:
        controls, identity = source_records(args.history, seed)
        selected = selected_brackets(controls)
        fields = {}
        for (case, _), (a, b, _) in selected.items():
            for z in (a, b):
                if (case, z) not in fields:
                    p = json.loads(
                        (args.work / f"seed{seed}" / f"z{z:g}.json").read_text()
                    )
                    if p["identity"] != dict(**identity, z=z):
                        raise ValueError(
                            "The spectral endpoints have inconsistent provenance"
                        )
                    f = p["cases"][case]
                    if (
                        f["source_sha256"] != controls[case, z]["source_sha256"]
                        or f["capacity_sha256"] != controls[case, z]["capacity_sha256"]
                    ):
                        raise ValueError(
                            "Source or density mismatch at the spectral endpoint"
                        )
                    fields[case, z] = f
        provenance.append(dict(**identity, unique_spectral_endpoints=len(fields)))
        for (case, target), (a, b, w) in selected.items():
            arm, slope = case.split("_")
            a_spec, b_spec = fields[case, a], fields[case, b]
            shell = sorted(
                published[seed, arm, target], key=lambda r: float(r["k_cMpc_inv"])
            )
            k = [float(r["k_cMpc_inv"]) for r in shell]
            for f in (a_spec, b_spec):
                if not (
                    np.allclose(f["k_cMpc_inv"], k, rtol=1e-12, atol=1e-14)
                    and f["modes"] == [int(r["modes"]) for r in shell]
                    and f["primary_shell"]
                    == [r["primary_shell"] == "True" for r in shell]
                ):
                    raise ValueError(
                        "Archived and regenerated physical Fourier shells differ"
                    )
            cs = interpolate_power(
                a_spec["delta2_B"],
                b_spec["delta2_B"],
                w,
                a_spec["mean_B"],
                b_spec["mean_B"],
            )
            prefix = f"{slope}_PC_"
            ref_brackets = {
                (
                    r[prefix + "status"],
                    float(r[prefix + "z_earlier"]),
                    float(r[prefix + "z_later"]),
                    float(r[prefix + "weight_later"]),
                )
                for r in shell
            }
            if len(ref_brackets) != 1:
                raise ValueError("Finite redshifts or weights vary across shells")
            status, fa, fb, fw = ref_brackets.pop()
            fa0, fb0, fw0 = bracket(
                {z: float(budget[seed, case, z]["pc_xHI_volume"]) for z in redshifts()},
                target,
            )
            if (
                status not in ("interpolated", "exact")
                or (fa, fb) != (fa0, fb0)
                or abs(fw - fw0) > 2e-7
            ):
                raise ValueError(
                    "Finite spectral brackets disagree with independently reconstructed Gadi history"
                )
            if not all(controls[case, z]["archive_control_pass"] for z in (fa, fb)):
                raise ValueError(
                    "A finite endpoint lacks independently reproduced stock/source scalar controls"
                )
            means = [
                float(budget[seed, case, z]["pc_xHI_mass"])
                * float(budget[seed, case, z]["total_capacity"])
                / 128**3
                for z in (fa, fb)
            ]
            first, last = (
                [float(r[prefix + "delta2_B_" + label]) for r in shell]
                for label in ("earlier", "later")
            )
            fs = interpolate_power(first, last, fw, *means)
            if not np.allclose(
                fs["raw"],
                [float(r[prefix + "delta2_B"]) for r in shell],
                rtol=1e-12,
                atol=0.0,
            ):
                raise ValueError(
                    "Published finite raw powers disagree with measured endpoints"
                )
            for i, r in enumerate(shell):
                row = dict(
                    seed=seed,
                    arm=arm,
                    slope=slope,
                    target=target,
                    k_cMpc_inv=k[i],
                    modes=int(r["modes"]),
                    primary=r["primary_shell"] == "True",
                )
                for method, spec, stat, z1, z2, weight in (
                    ("continuous", cs, "exact" if a == b else "interpolated", a, b, w),
                    ("finite", fs, status, fa, fb, fw),
                ):
                    row.update(
                        {
                            f"{method}_{key}": value
                            for key, value in dict(
                                status=stat,
                                z_earlier=z1,
                                z_later=z2,
                                weight_later=weight,
                                mean_B_at_target=spec["mean_B_at_target"],
                            ).items()
                        }
                    )
                    for name in ("raw", "normalized", "target_normalized"):
                        row[method + "_" + name] = (
                            None if spec[name] is None else float(spec[name][i])
                        )
                for name in ("raw", "normalized", "target_normalized"):
                    n, d = row["continuous_" + name], row["finite_" + name]
                    row[name + "_ratio"] = n / d if n is not None and d else None
                rows.append(row)
    if len({p["library_sha256"] for p in provenance}) != 1:
        raise ValueError("Mixed native libraries in final spectrum comparison")
    primary = [row for row in rows if row["primary"]]
    summary = dict(
        provenance=provenance,
        archived_matched_power_sha256=sha(PUBLISHED),
        observable="B=xHI*(1+delta); closed continuous ES over finite transport.",
        continuous="New native Fourier spectra from verified endpoints of the complete independently regenerated 128^3 coeval history.",
        finite="Published Gadi endpoint and target Fourier spectra. Endpoint mean B equals archived density-weighted neutral fraction times total capacity / grid volume in cells.",
        normalized_ratio="Each endpoint's power normalized by its own squared mean B, then interpolated linearly at fixed volume-averaged neutral fraction.",
        target_normalized_ratio="Interpolate raw power and mean B separately, then divide by interpolated mean B squared.",
        all_targets=summarize_shell_ratios(primary),
        per_target=[
            dict(
                target=t,
                **summarize_shell_ratios([r for r in primary if r["target"] == t]),
            )
            for t in TARGETS
        ],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "continuous_history_matched_power_N128.json", summary)
    save_csv(args.output / "continuous_history_matched_power_N128.csv.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("measure", "summarize"))
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--library", type=Path)
    p.add_argument("--initial-cache", type=Path)
    p.add_argument(
        "--history",
        required=True,
        type=Path,
        help="Working directory of continuous_history_native.py",
    )
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.action == "measure" and args.seed and args.library:
        measure(args)
    elif args.action == "summarize" and args.output:
        summarize(args)
    else:
        p.error("measure needs --seed and --library; summarize needs --output")
