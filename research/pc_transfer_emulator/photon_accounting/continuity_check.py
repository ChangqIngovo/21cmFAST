"""Measure stock and conservative ES responses to nested yield perturbations.

Use a frozen cumulative escaped-source grid and its native hydrogen density.
Track one stock barrier crossing selected without looking at the candidate.
At fixed density, the signed mass change can hide compensating cell changes.
The capacity-weighted L1 norm and maximum absolute change expose those shifts.
"""

import argparse
import hashlib
import json
import math
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from research.pc_transfer_emulator.budget_match.native import SLOPES, read_match
from research.pc_transfer_emulator.fesc_validation.protocol import SEEDS
from research.pc_transfer_emulator.native_replay import replay as stock_replay
from tools.validate_lagrangian_slope import ROOT, TEMPLATE, Native, sha

_MODES = {"stock_ES": 0, "global_budget_ES": 4, "continuous_budget_ES": 5}
_F32_EPS = float(np.finfo("f4").eps)
# Bound two separately rounded xHI fields and FFT/threshold roundoff near a cell.
_FIELD_FLOOR = 16 * _F32_EPS
# A single normalized, hydrogen-weighted sum of delivered float32 neutral fractions.
_MASS_FLOOR = 8 * _F32_EPS


def _sum(values: np.ndarray) -> float:
    return float(np.sum(values, dtype=np.float64))


def _response(
    left: np.ndarray,
    right: np.ndarray,
    capacity: np.ndarray,
    index: tuple[int, ...],
    q0: float,
    q1: float,
) -> dict[str, float]:
    if not q1 > q0:
        raise ValueError("The photon perturbation is below input resolution")
    delta = np.asarray(left, dtype=np.float64) - right
    mass = _sum(capacity)
    signed = _sum(capacity * delta) / mass
    endpoint_errors = [
        abs(_sum(capacity * (1 - np.asarray(x, dtype=np.float64))) / mass - min(q, 1.0))
        for x, q in ((left, q0), (right, q1))
    ]
    return {
        "delta_ions_per_H": signed,
        "delta_ions_minus_expected": signed - (min(q1, 1.0) - min(q0, 1.0)),
        "mass_weighted_l1": _sum(capacity * np.abs(delta)) / mass,
        "selected_cell_change": float(delta[index]),
        "max_abs_cell_change": float(np.max(np.abs(delta))),
        "max_endpoint_mass_error": max(endpoint_errors),
    }


def _brackets(
    stock: Callable[[float], np.ndarray],
    depth: int,
) -> tuple[tuple[int, ...], float, dict[int, tuple[float, float]]]:
    if not 8 <= depth <= 18:
        raise ValueError("Use 8-18 refinements with float32 source fields")
    factors = np.linspace(0.8, 1.2, 9)
    before = stock(float(factors[0]))
    largest = 0.0
    selected = None
    for f, g in pairwise(factors):
        after = stock(float(g))
        diff = before.astype("f8") - after
        idx = tuple(map(int, np.unravel_index(int(np.argmax(diff)), diff.shape)))
        if diff[idx] > largest:
            largest = float(diff[idx])
            selected = (
                float(f),
                float(g),
                idx,
                (float(before[idx]) + float(after[idx])) / 2,
            )
        before = after
    if selected is None:
        raise ValueError("Could not bracket a decreasing stock cell")
    lo, hi, idx, level = selected
    brackets = {0: (lo, hi)}
    for n in range(1, depth + 1):
        mid = (lo + hi) / 2
        if stock(mid)[idx] >= level:
            lo = mid
        else:
            hi = mid
        if n in {depth - 8, depth - 4, depth}:
            brackets[n] = (lo, hi)
    return idx, level, brackets


def _criteria(coarse: dict[str, float], fine: dict[str, float]) -> dict[str, bool]:
    # Last four bisections shrink the input by 16. Require at least fourfold
    # contraction of the two spatial measures, allowing the float32 noise floor.
    return {
        "endpoint_mass": fine["max_endpoint_mass_error"] <= _MASS_FLOOR,
        "delta_mass": abs(fine["delta_ions_minus_expected"]) <= 2 * _MASS_FLOOR,
        "mass_weighted_l1_contracts": fine["mass_weighted_l1"]
        <= 0.25 * coarse["mass_weighted_l1"] + _FIELD_FLOOR,
        "max_abs_cell_contracts": fine["max_abs_cell_change"]
        <= 0.25 * coarse["max_abs_cell_change"] + _FIELD_FLOOR,
    }


def _validate_matched_arrays(
    fields: dict[str, np.ndarray], record: dict, grid: int
) -> None:
    if any(
        fields[k].shape != (grid,) * 3 or fields[k].dtype != np.dtype(dt)
        for k, dt in stock_replay.DTYPES.items()
    ):
        raise ValueError(
            "Matched archive field dtype or geometry differs from the native contract"
        )
    if stock_replay.fingerprint(fields) != record["array_sha256"]:
        raise ValueError("Matched field hash differs from the original stock receipt")


def _load(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as blob:
        if "metadata_json" in blob:
            meta = json.loads(blob["metadata_json"].item())
            src, cap, stock = (blob[k] for k in ("source", "capacity", "native_ES_xHI"))
            for k, array in (
                ("source", src),
                ("capacity", cap),
                ("native_ES_xHI", stock),
            ):
                if (
                    hashlib.sha256(array.tobytes()).hexdigest()
                    != meta["array_sha256"][k]
                ):
                    raise ValueError(f"Archive hash mismatch for {k}")
            identity = {"seed": meta["seed"], "z": meta["z"], "box": meta["box_cMpc"]}
        elif path.name == "native.npz":
            folder = path.parent
            # read_match verifies the original receipt, archive, exact effective yield,
            # budget-match tolerances and pinned L-INTEGRAL input configuration.
            match = read_match(folder)
            if (
                folder.name != f"z{match['z']:g}"
                or folder.parent.name != f"seed{match['seed']}"
                or folder.parent.parent.name != match["scenario"]
            ):
                raise ValueError(
                    "Matched archive does not belong to the requested scenario, seed or redshift"
                )
            record = json.loads((folder / "stock_receipt.json").read_text())
            fields = {k: blob[k] for k in stock_replay.DTYPES}
            geo = record["identity"]["geometry"]
            _validate_matched_arrays(fields, record, geo["dimension"])
            src, cap, stock = (fields[k] for k in ("s", "c", "x"))
            identity = {
                "seed": match["seed"],
                "z": match["z"],
                "arm": "matched",
                "alpha_esc": record["identity"]["astro_overrides"]["ALPHA_ESC"],
                "astro_overrides": record["identity"]["astro_overrides"],
                "hires_density_sha256": record["initial_density_sha256"],
                "receipt_sha256": match["stock_receipt_sha256"],
                "matched_target_archive_sha256": match["target_archive_sha256"],
                "box": geo["box_len"],
            }
        else:
            meta = json.loads(path.with_name("identity.json").read_text())
            src, cap, stock = (blob[k] for k in ("s", "c", "x"))
            identity = {k: meta[k] for k in ("seed", "z", "arm", "alpha_esc")}
            identity.update(
                box=meta["L"], hires_density_sha256=meta["hires_density_sha256"]
            )
    if (
        src.shape != cap.shape
        or src.shape != stock.shape
        or src.ndim != 3
        or len(set(src.shape)) != 1
        or not np.isfinite(cap).all()
        or np.any(cap <= 0)
        or not np.isfinite(src).all()
        or np.any(src < 0)
        or _sum(src) <= 0
        or not np.isfinite(stock).all()
        or np.any((stock < 0) | (stock > 1))
        or identity["box"] != 256
    ):
        raise ValueError(
            f"Invalid L256 source, hydrogen capacity or stock field in {path}"
        )
    return src, cap, stock, identity


def _solver(
    src: np.ndarray, cap: np.ndarray, identity: dict, library: Path, package: Path
) -> Callable[..., tuple[float, np.ndarray]]:
    z = identity["z"]
    grid = src.shape[0]
    native = Native(library, grid, package / "src", TEMPLATE, package / "_data")
    for name, value in identity.get("astro_overrides", {}).items():
        setattr(native.astro, name, 10.0**value if name == "F_ESC10_ACG" else value)
    delta = np.ascontiguousarray(cap - 1.0, dtype="f4")
    if not np.array_equal(1.0 + delta.astype("f8"), cap):
        raise ValueError("Cannot recover the native float32 density from capacity")
    density, _ = native.box("PerturbedField")
    density.density = native.ffi.from_buffer("float[]", delta)
    ic, _ = native.box("InitialConditions")
    source, _ = native.box("EmissivityFields")
    source.log10_mturn_acg_ave = math.log10(
        max(
            native.c.atomic_cooling_threshold(z),
            native.astro.M_TURN_STELLAR_FEEDBACK,
        )
    )
    total_h = _sum(cap)

    def evaluate(
        factor: float, mode: int, *, translate: bool = False
    ) -> tuple[float, np.ndarray]:
        scaled = np.ascontiguousarray(src.astype(np.float64) * factor, dtype="f4")
        current_density = density
        if translate:
            scaled = np.roll(scaled, 1, axis=0)
            translated_delta = np.roll(delta, 1, axis=0)
            current_density, _ = native.box("PerturbedField")
            current_density.density = native.ffi.from_buffer(
                "float[]", translated_delta
            )
        source.n_ion = native.ffi.from_buffer("float[]", scaled)
        audit, x = native.ionize(ic, current_density, source, z, mode)
        if translate:
            x = np.roll(x, -1, axis=0)
        if mode and audit.pc_status not in {1, 2, 3}:
            raise RuntimeError(f"Inactive native photon budget for mode {mode}")
        if not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
            raise ValueError(f"Invalid delivered field at factor={factor}, mode={mode}")
        return _sum(scaled) / total_h, x

    return evaluate


def _run_case(
    path: Path, library: Path, depth: int, pivot: float | None, package: Path
) -> dict:
    src, cap, archived_stock, identity = _load(path)
    grid = src.shape[0]
    total_h = _sum(cap)
    source_per_h = _sum(src) / total_h
    # The archival N128 low-redshift case is saturated at its original yield.
    # An explicit pivot can move the same source geometry into the unsaturated regime.
    scale = 1.0 if pivot is None else pivot / source_per_h

    evaluate = _solver(src, cap, identity, library, package)
    _, baseline = evaluate(1.0, 0)
    stock_max = float(np.max(np.abs(baseline.astype(float) - archived_stock)))
    # Supply the measured difference even for independent builds of the native FFT.
    idx, level, brackets = _brackets(lambda f: evaluate(f * scale, 0)[1], depth)
    rows = {}
    translation = {}
    for n, (f, g) in sorted(brackets.items()):
        methods = {}
        for label, mode in _MODES.items():
            q0, left = evaluate(f * scale, mode)
            q1, right = evaluate(g * scale, mode)
            methods[label] = _response(left, right, cap, idx, q0, q1)
            if n == depth and label == "continuous_budget_ES":
                # With periodic boundaries, shifting both input fields by one cell
                # and undoing the shift leaves every physical input unchanged.
                _, shifted = evaluate(f * scale, mode, translate=True)
                error = np.abs(left.astype("f8") - shifted)
                translation = {
                    "shift_in_grid_cells": [1, 0, 0],
                    "max_abs_cell_error": float(error.max()),
                    "mass_weighted_l1": _sum(error * cap) / total_h,
                }
        rows[n] = {
            "factor_lo": f * scale,
            "factor_hi": g * scale,
            "photons_per_H_lo": q0,
            "photons_per_H_hi": q1,
            "delta_photons_per_H": q1 - q0,
            "methods": methods,
        }
    if not 0 < rows[0]["photons_per_H_lo"] < rows[0]["photons_per_H_hi"] < 1:
        raise ValueError(
            "Use an unsaturated bracket; specify --pivot-photons-per-h if needed"
        )
    coarse_jump = rows[0]["methods"]["stock_ES"]["selected_cell_change"]
    fine_jump = rows[depth]["methods"]["stock_ES"]["selected_cell_change"]
    # A smooth cell can straddle a level too. Require a resolved, persistent
    # discontinuity in the stock control before attributing a fix to the candidate.
    if fine_jump <= _FIELD_FLOOR or fine_jump < 0.5 * coarse_jump:
        raise ValueError("No persistent stock threshold jump in the selected bracket")
    tests = {
        label: _criteria(
            rows[depth - 4]["methods"][label], rows[depth]["methods"][label]
        )
        for label in _MODES
    }
    return {
        **identity,
        "dimension": grid,
        "archive_sha256": sha(path),
        "source_sha256": hashlib.sha256(src.tobytes()).hexdigest(),
        "capacity_sha256": hashlib.sha256(cap.tobytes()).hexdigest(),
        "stock_archive_max_absolute_difference": stock_max,
        "stock_archive_reproduced": stock_max <= 8 * _F32_EPS,
        "pivot_photons_per_H": source_per_h * scale,
        "selected_cell": list(idx),
        "stock_crossing_level": level,
        "same_input_periodic_translation": translation,
        "nested_intervals": rows,
        "finest_tests": tests,
        "continuous_budget_passed": all(tests["continuous_budget_ES"].values()),
    }


def _campaign_build(work: Path) -> tuple[Path, Path]:
    build = work / "build"
    directory = build / "native_build"
    manifest = json.loads((directory / "build_manifest.json").read_text())
    source = directory / "source"
    extension = (source / manifest["extension"]).resolve()
    if (
        manifest["schema"] != 1
        or manifest["run"] != str(build.resolve())
        or (build / "revision.txt").read_text().strip() != work.name
        or not extension.is_relative_to(source.resolve())
        or sha(extension) != manifest["extension_sha256"]
        or sha(TEMPLATE) != stock_replay.TEMPLATE_SHA
    ):
        raise ValueError(
            "Native build does not match the campaign revision, binary or template"
        )
    return extension, source / "src/py21cmfast"


def _check_pair(cases: list[dict]) -> bool:
    a, b = cases
    return (
        a["stock_archive_reproduced"]
        and b["stock_archive_reproduced"]
        and [a["alpha_esc"], b["alpha_esc"]] == [-0.5, 0.5]
        and all(
            a[k] == b[k]
            for k in (
                "seed",
                "z",
                "capacity_sha256",
                "hires_density_sha256",
                "matched_target_archive_sha256",
            )
        )
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--shared-library", type=Path, help="Use explicit --fields and --output"
    )
    group.add_argument(
        "--work",
        type=Path,
        help="Production campaign directory containing build/native_build",
    )
    parser.add_argument("--matched", type=Path, help="Production budget_match campaign")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--fields", nargs="+", type=Path)
    parser.add_argument("--depth", type=int, default=16)
    parser.add_argument("--pivot-photons-per-h", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.pivot_photons_per_h is not None and not 0 < args.pivot_photons_per_h < 1:
        parser.error("--pivot-photons-per-h must be in (0, 1)")
    if args.work:
        if (
            not args.matched
            or not args.seed
            or args.fields
            or args.output
            or args.pivot_photons_per_h is not None
        ):
            parser.error(
                "--work requires --matched and --seed, and uses the original matched yields"
            )
        work = args.work.resolve()
        library, package = _campaign_build(work)
        files = [
            args.matched / "native" / name / f"seed{args.seed}" / "z7.5" / "native.npz"
            for name in SLOPES
        ]
        output = work / "continuity" / f"seed{args.seed}.json"
    else:
        if not args.fields or not args.output or args.matched or args.seed:
            parser.error("--shared-library requires --fields and --output")
        library, package = args.shared_library, ROOT / "src/py21cmfast"
        files, output = args.fields, args.output
    result = {
        "native_library_sha256": sha(library),
        "native_template_sha256": sha(TEMPLATE),
        "normalized_endpoint_mass_tolerance": _MASS_FLOOR,
        "absolute_spatial_contraction_floor": _FIELD_FLOOR,
        "required_contraction_over_four_bisections": 0.25,
        "depth": args.depth,
        "cases": [
            _run_case(p, library, args.depth, args.pivot_photons_per_h, package)
            for p in files
        ],
    }
    result["all_passed"] = all(
        case["continuous_budget_passed"] for case in result["cases"]
    )
    if args.work:
        result["campaign_commit"] = work.name
        result["matched_pair_passed"] = _check_pair(result["cases"])
        result["all_passed"] &= result["matched_pair_passed"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=output.parent, delete=False) as tmp:
        json.dump(result, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    Path(tmp.name).replace(output)
    if not result["all_passed"]:
        raise SystemExit(
            "Continuous-budget criteria failed. See the saved per-case measurements."
        )


if __name__ == "__main__":
    _main()
