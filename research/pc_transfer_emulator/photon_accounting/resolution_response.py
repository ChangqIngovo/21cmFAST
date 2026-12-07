"""Measure the matched escape-fraction slope at three spatial resolutions.

Supply grid directories produced by tools.validate_lagrangian_slope --save-fields
for z=7.5 and the campaign seeds. Run the finite solver on block means of each
N128 source/capacity pair and on independently regenerated native N64 inputs.
N32/N128 reference endpoints come from the archived, validated campaign products.
"""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from research.pc_analytic import packed_reference
from research.pc_transfer_emulator.fesc_validation.protocol import SEEDS
from research.pc_transfer_emulator.photon_accounting.continuity_check import _solver
from research.pc_transfer_emulator.validated.run import write
from tools.validate_lagrangian_slope import ROOT, TEMPLATE, sha

HERE = Path(__file__).resolve().parent
VERIFY = HERE / "verification"
BASELINES = {
    "N32": VERIFY / "continuous_history_N32.csv.gz",
    "N128": VERIFY / "continuous_es_N128_36_fields.json",
    "N128_finite": HERE.parent / "budget_match/results_l256/budget_audit.csv",
    "field_reference": HERE / "finite_controls_N128_remaining.json",
}
METHODS = ("stock", "continuous", "finite")
SLOPES = {"falling": -0.5, "rising": 0.5}


def block_mean(a: np.ndarray, n: int) -> np.ndarray:
    """Volume-average equal-size cubic blocks on a common periodic lattice."""
    if a.ndim != 3 or len(set(a.shape)) != 1 or n <= 0 or a.shape[0] % n:
        raise ValueError("Expected a cube exactly divisible by the coarse grid")
    r = a.shape[0] // n
    coarse = a.reshape(n, r, n, r, n, r).mean(axis=(1, 3, 5), dtype=np.float64)
    if not np.isclose(coarse.mean(), a.mean(dtype=float), rtol=1e-14, atol=1e-15):
        raise ValueError("Block average changed the physical volume integral")
    return coarse


def _digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def _mass(x, c):
    return float(np.sum(c * x, dtype=float) / c.sum(dtype=float))


def _source_excess(s, c):
    return float(np.maximum(s - c, 0.0).sum(dtype=float) / s.sum(dtype=float))


def _field_path(base, seed, slope):
    return base / f"seed{seed}/z7.5/matched_{slope}/fields.npz"


def _inputs(path, seed, slope, n):
    ident = json.loads(path.with_name("identity.json").read_text())
    if (
        ident["N"],
        ident["DIM"],
        ident["L"],
        ident["z"],
        ident["seed"],
        ident["alpha_esc"],
        ident["arm"],
    ) != (n, 3 * n, 256.0, 7.5, seed, SLOPES[slope], "matched"):
        raise ValueError(f"Unexpected source identity in {path}")
    with np.load(path, allow_pickle=False) as f:
        s, c = f["s"], f["c"]
    if s.shape != (n, n, n) or c.shape != s.shape:
        raise ValueError(f"Unexpected source or capacity shape in {path}")
    q = s.mean(dtype=float) / c.mean(dtype=float)
    if abs(q - ident["native_audit"]["emitted_per_atom"]) > 1e-12:
        raise ValueError(f"Source budget differs from its native receipt in {path}")
    return ident, s, c


def _solve(
    path, seed, slope, n, kind, library, threads, work, *, scale=1.0, target=None
):
    prior_side = 128 if kind == "blocked" else n
    ident, s, c = _inputs(path, seed, slope, prior_side)
    archive_sha = sha(path)
    smean, cmean = s.mean(dtype=float), c.mean(dtype=float)
    if kind == "blocked":
        s, c = block_mean(s, n), block_mean(c, n)
    if target is not None:
        s = s.astype(np.float64) * scale
        if abs(s.mean() / cmean - target) > 1e-8:
            raise ValueError(
                "Common scaling misses the N128 flat budget by >1e-8 photons/H"
            )
    dest = work / kind / f"N{n}" / f"{seed}_{SLOPES[slope]:g}.json"
    signature = {
        "native_library_sha256": sha(library),
        "native_template_sha256": sha(TEMPLATE),
        "source_archive_sha256": archive_sha,
        "coarse_source_sha256": _digest(s),
        "coarse_capacity_sha256": _digest(c),
        "mode": kind,
        "grid": n,
        "alpha_esc": SLOPES[slope],
        "seed": seed,
        "z": 7.5,
        "initial_density_sha256": ident["hires_density_sha256"],
    }
    if target is not None:
        signature.update(source_rescale_factor=scale, target_N128_flat_E_over_C=target)
    kernels = {
        p: sha(Path(packed_reference.__file__).with_name(p))
        for p in ("packed_reference.cpp", "transport_kernel.cpp")
    }
    if dest.exists():
        saved = json.loads(dest.read_text())
        if (
            any(saved.get(k) != v for k, v in signature.items())
            or saved["teacher"]["kernel_sha256"] != kernels
        ):
            raise ValueError(f"Stale resolution receipt in {dest}")
        return dict(saved, source_excess_fraction=_source_excess(s, c))
    finite, audit = packed_reference.solve(
        s, c, box_len=256.0, redshift=7.5, threads=threads
    )
    native_c = 1.0 + (c - 1.0).astype("f4").astype(float)
    solve = _solver(s, native_c, ident, library, ROOT / "src/py21cmfast")
    q, stock = solve(1.0, 0)
    _, corrected = solve(1.0, 5)
    row = dict(
        signature,
        source_grid_before=prior_side,
        initial_grid=ident["DIM"],
        effective_pop2_ion=ident["native_audit"]["effective_pop2_ion"],
        mean_photons_per_fine_cell_volume=float(smean),
        mean_H_per_fine_cell_volume=float(cmean),
        original_E_over_C=float(smean / cmean),
        finite_E_over_C=audit["emitted"] / float(c.sum()),
        native_E_over_C=q,
        finite_volume=float(finite.mean()),
        finite_mass=_mass(finite, c),
        stock_volume=float(stock.mean(dtype=float)),
        stock_mass=_mass(stock, native_c),
        continuous_volume=float(corrected.mean(dtype=float)),
        continuous_mass=_mass(corrected, native_c),
        source_excess_fraction=_source_excess(s, c),
        finite_sha256=_digest(finite),
        teacher=audit,
    )
    write(dest, row)
    return row


def _csv(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return list(csv.DictReader(f))


def _archived(grid, path, seed, slope, baseline, finite):
    ident, s, c = _inputs(path, seed, slope, grid)
    audit = ident["native_audit"]
    item = baseline[seed, slope]
    src = _digest(s)
    if (grid == 32 and src != item["source_sha256"]) or (
        grid == 128 and sha(path) != item["input_archive_sha256"]
    ):
        raise ValueError(f"Source hash differs from validated N{grid} field at {path}")
    q = float(s.mean(dtype=float) / c.mean(dtype=float))
    result = {
        "grid": grid,
        "seed": seed,
        "slope": slope,
        "mode": "native",
        "source_grid_before": grid,
        "initial_grid": 3 * grid,
        "initial_density_sha256": ident["hires_density_sha256"],
        "source_sha256": src,
        "capacity_sha256": _digest(c),
        "source_excess_fraction": _source_excess(s, c),
        "native_E_over_C": q,
        "effective_pop2_ion": audit["effective_pop2_ion"],
    }
    if grid == 32:
        result.update(
            stock_volume=audit["stock_volume"],
            stock_mass=audit["stock_mass"],
            finite_volume=float(item["finite_xV"]),
            finite_mass=float(item["finite_xM"]),
            continuous_volume=float(item["xV"]),
            continuous_mass=float(item["xM"]),
            finite_E_over_C=float(item["emitted_per_H"]),
        )
    else:
        a = finite[seed, slope]
        cap = float(a["total_capacity"])
        if (
            abs(float(a["pc_xHI_volume"]) - item["finite_archive_volume"]) > 1e-14
            or abs(
                abs(q - float(a["total_source_photons"]) / cap)
                - item["abs_E_over_C_vs_Gadi"]
            )
            > 1e-12
        ):
            raise ValueError(
                "N128 source/field differs from the checked archival comparison"
            )
        result.update(
            stock_volume=item["native_archive_volume"],
            stock_mass=item["native_archive_mass"],
            continuous_volume=item["closed_volume"],
            continuous_mass=item["closed_mass"],
            finite_volume=item["finite_archive_volume"],
            finite_mass=item["finite_archive_mass"],
            finite_E_over_C=float(a["total_source_photons"]) / cap,
            escaped_per_H=float(a["pc_escaped_photons"]) / cap,
            unresolved_per_H=float(a["pc_unresolved_photons"]) / cap,
            finite_relative_ledger=float(a["pc_relative_ledger"]),
        )
    return result


def _compact(row, slope):
    keep = (
        "grid",
        "seed",
        "mode",
        "source_grid_before",
        "initial_grid",
        "initial_density_sha256",
        "finite_E_over_C",
        "native_E_over_C",
        "effective_pop2_ion",
        "source_excess_fraction",
        "finite_sha256",
    )
    data = {k: row[k] for k in keep}
    data.update(
        {f"{m}_{w}": row[f"{m}_{w}"] for m in METHODS for w in ("volume", "mass")}
    )
    a = row["teacher"]
    if (a["directions"], a["exposure_steps"], a["complete"]) != (96, 32, True) or a[
        "relative_photon_residual"
    ] > 1e-10:
        raise ValueError("Finite solver did not meet its fixed contract")
    cap = a["emitted"] / row["finite_E_over_C"]
    if "target_N128_flat_E_over_C" in row:
        data.update(
            source_rescale_factor=row["source_rescale_factor"],
            target_N128_flat_E_over_C=row["target_N128_flat_E_over_C"],
        )
    if row["mode"] == "blocked":
        data["block_budget_roundoff"] = (
            row["finite_E_over_C"] - row["original_E_over_C"]
        )
    data.update(
        slope=slope,
        source_sha256=row["coarse_source_sha256"],
        capacity_sha256=row["coarse_capacity_sha256"],
        escaped_per_H=a["escaped_photons"] / cap,
        unresolved_per_H=a["unresolved_photons"] / cap,
        finite_relative_ledger=a["relative_photon_residual"],
    )
    return data


def _contrasts(rows):
    cases = {(r["seed"], r["slope"]): r for r in rows}
    pairs = []
    for seed in SEEDS:
        lo, hi = (cases[seed, k] for k in SLOPES)
        if (
            hi["initial_density_sha256"] != lo["initial_density_sha256"]
            or hi["capacity_sha256"] != lo["capacity_sha256"]
        ):
            raise ValueError(
                f"The slopes do not share the same density for seed {seed}"
            )
        pair = {
            "seed": seed,
            "mean_E_over_C": (hi["finite_E_over_C"] + lo["finite_E_over_C"]) / 2,
            "delta_E_over_C": hi["finite_E_over_C"] - lo["finite_E_over_C"],
            "rising_source_excess_fraction": hi["source_excess_fraction"],
            "falling_source_excess_fraction": lo["source_excess_fraction"],
        }
        for m in METHODS:
            dv = hi[f"{m}_volume"] - lo[f"{m}_volume"]
            dm = hi[f"{m}_mass"] - lo[f"{m}_mass"]
            pair.update(
                {
                    f"{m}_delta_volume": dv,
                    f"{m}_delta_mass": dm,
                    f"{m}_delta_covariance": dm - dv,
                }
            )
        pairs.append(pair)
    return {
        "seeds": pairs,
        "means": {
            k: float(np.mean([p[k] for p in pairs])) for k in pairs[0] if k != "seed"
        },
    }


def run(args):
    """Compare paired slopes on fixed fields and on native grids."""
    b32 = {
        (int(r["seed"]), r["slope"]): r
        for r in _csv(BASELINES["N32"])
        if float(r["z"]) == 7.5 and r["arm"] == "matched"
    }
    b128 = {
        (r["seed"], r["slope"]): r
        for r in json.loads(BASELINES["N128"].read_text())["case_rows"]
        if r["z"] == 7.5 and r["arm"] == "matched"
    }
    finite128 = {
        (int(r["seed"]), r["case"].removeprefix("matched_")): r
        for r in _csv(BASELINES["N128_finite"])
        if float(r["z"]) == 7.5 and r["case"].startswith("matched_")
    }
    flat128 = {
        int(row["seed"]): float(row["total_source_photons"])
        / float(row["total_capacity"])
        for row in _csv(BASELINES["N128_finite"])
        if float(row["z"]) == 7.5 and row["case"] == "original_flat"
    }
    sets = {}
    for kind, n, base in (
        ("native", 32, args.native32),
        ("native", 128, args.native128),
        ("blocked", 32, args.native128),
        ("blocked", 64, args.native128),
        ("native", 64, args.native64),
        ("fixed_budget", 64, args.native64),
    ):
        group = []
        for seed in SEEDS:
            scale, target = 1.0, None
            if kind == "fixed_budget":
                target = flat128[seed]
                parents = [
                    r["native_E_over_C"]
                    for r in sets["native_N64"]
                    if r["seed"] == seed
                ]
                scale = target / float(np.mean(parents))
            for slope in SLOPES:
                path = _field_path(base, seed, slope)
                if kind == "native" and n != 64:
                    group.append(
                        _archived(
                            n, path, seed, slope, b32 if n == 32 else b128, finite128
                        )
                    )
                else:
                    raw = _solve(
                        path,
                        seed,
                        slope,
                        n,
                        "independent" if kind == "native" else kind,
                        args.shared_library,
                        args.threads,
                        args.work,
                        scale=scale,
                        target=target,
                    )
                    group.append(_compact(raw, slope))
        sets[f"{kind}_N{n}"] = group
    checked = {
        (row["seed"], row["alpha_esc"]): row
        for row in json.loads(BASELINES["field_reference"].read_text())["measurements"]
        if row["arm"] == "matched" and row["z"] == 7.5
    }
    for fine in sets["native_N128"]:
        seed, slope = fine["seed"], fine["slope"]
        field = checked[seed, SLOPES[slope]]
        fine["paired_field_archive_sha_matches"] = (
            sha(_field_path(args.native128, seed, slope)) == field["fields_sha256"]
        )
        fine["paired_field_finite_volume"] = field["teacher_xHI_volume"]
        fine["paired_field_finite_mass"] = field["teacher_xHI_mass"]
    all_groups = {k: _contrasts(rows) for k, rows in sets.items()}
    write(
        args.output,
        {
            "redshift": 7.5,
            "box_cMpc": 256.0,
            "slope_pair": [-0.5, 0.5],
            "contrast": "rising minus falling",
            "spatial_resolution_cMpc": {"N32": 8.0, "N64": 4.0, "N128": 2.0},
            "definitions": {
                "blocked": "Both cumulative photon and H capacity densities are volume-averaged on the same N128 realization. Each finite coarse solve retains the physical box, opacity and initial neutral state. N128 fields below use the checked archival endpoints.",
                "native": "Native L-INTEGRAL fields are generated separately at DIM=3N with the same seed and a fresh flat-slope target per resolution. They do not preserve the N128 Fourier phases by restriction.",
                "fixed_budget": "Keep the independently regenerated N64 source shapes and gas density. Multiply both slopes of each seed by the same float64 constant, matching the archived original_flat N128 photons/H to 1e-8 absolute per H. Re-run all solvers on these arrays.",
                "effective_pop2_ion": "Native yield used to generate the unscaled source. The fixed budget intervention subsequently multiplies this source by source_rescale_factor.",
                "finite_mass": "Volume-weighted mean of density times xHI divided by mean density.",
                "source_excess_fraction": "Sum of max(source-H capacity, 0) divided by total photons, measured before transport. This is the share of emission that cannot fit in its source cell.",
                "delta_covariance": "Delta(xHI_mass - xHI_volume) between the two slopes.",
                "finite_E_over_C": "Photons per H in the finite reference input. Scale by physical cell volume when comparing integrated counts across grids.",
                "native_E_over_C": "Native ABI rounds density contrast and cumulative photons to float32.",
                "N128": "Finite and stock N128 endpoints come from the Gadi archive. The continuous field and all coarse inputs use the checked source replay at the same seed.",
            },
            "provenance": {
                "baselines": {
                    k: {"filename": str(p.relative_to(ROOT)), "sha256": sha(p)}
                    for k, p in BASELINES.items()
                },
                "native_library_sha256": sha(args.shared_library),
                "native_template_sha256": sha(TEMPLATE),
                "finite_kernels": {
                    p: sha(Path(packed_reference.__file__).with_name(p))
                    for p in ("packed_reference.cpp", "transport_kernel.cpp")
                },
                "finite_settings": {
                    "directions": 96,
                    "doses": 32,
                    "initial_xHI": 1.0,
                    "boundary": "source_periodic_cube",
                    "nH_mean_comoving_cm3": packed_reference.CAMPAIGN_NH,
                    "sigma_cm2": packed_reference.CAMPAIGN_SIGMA,
                },
            },
            "paired": all_groups,
            "cases": sets,
        },
    )


def main():
    """Collect native baselines and run the spatial-resolution intervention."""
    parser = argparse.ArgumentParser(description=__doc__)
    for n in (32, 64, 128):
        parser.add_argument(
            f"--native{n}",
            type=Path,
            required=True,
            help=f"N{n} directory containing seed*/z7.5/matched_*/fields.npz",
        )
    parser.add_argument("--shared-library", type=Path, required=True)
    parser.add_argument(
        "--work",
        type=Path,
        required=True,
        help="Checkpoint directory for individual solves",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
