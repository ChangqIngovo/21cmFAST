"""Translate paired native source fields relative to the same fixed gas at one epoch."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from research.pc_analytic import solver
from research.pc_analytic.packed_reference import CAMPAIGN_NH, CAMPAIGN_SIGMA
from research.pc_transfer_emulator.validated.run import write
from tools.validate_lagrangian_slope import sha


def digest(array: np.ndarray) -> str:
    """Return the SHA-256 digest of the array in C order."""
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def fields(folder: Path) -> tuple[dict, dict, np.ndarray]:
    """Load both matched native maps and verify the two slopes share their gas and ICs."""
    sources, records = {}, {}
    gas = None
    geometry = None
    for label, slope in (("falling", -0.5), ("rising", 0.5)):
        path = folder / f"matched_{label}" / "fields.npz"
        meta = json.loads(path.with_name("identity.json").read_text())
        with np.load(path, allow_pickle=False) as data:
            s, c = data["s"], data["c"]
        shape = (meta["N"],) * 3
        key = {
            k: meta[k] for k in ("seed", "z", "L", "N", "DIM", "hires_density_sha256")
        }
        if meta["arm"] != "matched" or meta["alpha_esc"] != slope or meta["N"] % 2:
            raise ValueError("Expected matched +/-0.5 sources on an even grid")
        if (
            s.shape != shape
            or c.shape != shape
            or not np.isfinite(s).all()
            or not np.isfinite(c).all()
            or np.any(s < 0)
            or np.any(c <= 0)
            or s.sum(dtype=float) == 0
        ):
            raise ValueError("Invalid source or hydrogen capacity")
        budget = s.sum(dtype=float) / c.sum(dtype=float)
        if not np.isclose(budget, meta["native_audit"]["emitted_per_atom"], rtol=1e-12):
            raise ValueError("Native source total disagrees with its receipt")
        if gas is not None and (geometry != key or not np.array_equal(c, gas)):
            raise ValueError("The two native inputs do not share their ICs and gas")
        gas, geometry = c, key
        sources[label] = s
        records[label] = {
            "source_sha256": digest(s),
            "archive_sha256": sha(path),
            "emitted_per_H": float(budget),
        }
    if not np.isclose(
        records["rising"]["emitted_per_H"],
        records["falling"]["emitted_per_H"],
        rtol=1e-6,
        atol=0,
    ):
        raise ValueError("Source budgets are unmatched")
    return dict(**geometry, gas_sha256=digest(gas), native=records), sources, gas


def solve_case(
    source: np.ndarray,
    gas: np.ndarray,
    meta: dict,
    directions: int,
    doses: int,
    threads: int,
) -> dict:
    """Recount the finite field and its density-weighting contribution."""
    result = solver.solve(
        source,
        gas,
        box_len=meta["L"],
        redshift=meta["z"],
        nH_mean_comoving_cm3=CAMPAIGN_NH,
        sigma_cm2=CAMPAIGN_SIGMA,
        directions=directions,
        exposure_steps=doses,
        threads=threads,
        exhaustion_tolerance=1e-7,
        boundary="source_periodic_cube",
    )
    audit = result["audit"]
    if (
        not audit["complete"]
        or not audit["ledger_passed"]
        or audit["unemitted_photons"] != 0
    ):
        raise ValueError("Incomplete finite transport solution")
    neutral = 1 - result["ionized"] / gas
    delta = gas / gas.mean(dtype=float) - 1
    mean = neutral.mean(dtype=float)
    mass = np.average(neutral, weights=gas)
    weighting = np.mean(delta * (neutral - mean))
    if abs(mass - mean - weighting) > 1e-12:
        raise ArithmeticError("Mass and volume weighting disagree")
    contrast_s = source.astype(float) / source.mean(dtype=float) - 1
    return {
        "xHI_volume": float(mean),
        "xHI_mass": float(mass),
        "cov_xHI_delta": float(weighting),
        "cov_source_delta": float(np.mean(contrast_s * delta)),
        "escaped_per_H": audit["escaped_photons"] / audit["atom_total"],
        "remaining_per_H": audit["remaining_photons"] / audit["atom_total"],
        "ledger": audit["relative_photon_residual"],
    }


def compare(folder: Path, directions: int, doses: int, threads: int) -> dict:
    """Apply the same four source displacements to both slopes at fixed density."""
    meta, sources, gas = fields(folder)
    translations = {}
    for axis, name in ((None, "native"), (0, "x"), (1, "y"), (2, "z")):
        cases = {}
        for label, s in sources.items():
            moved = s if axis is None else np.roll(s, s.shape[axis] // 2, axis=axis)
            if not np.isclose(moved.sum(dtype=float), s.sum(dtype=float), rtol=1e-14):
                raise ValueError("Translation changed the photon budget")
            # Translation preserves every source auto-power mode, including shot noise.
            unshifted = np.abs(np.fft.rfftn(s.astype(float))) ** 2
            p = np.abs(np.fft.rfftn(moved.astype(float))) ** 2
            signal = np.max(unshifted.ravel()[1:])
            power_error = (
                float(np.max(np.abs((p - unshifted).ravel()[1:])) / signal)
                if signal
                else 0.0
            )
            if power_error > 1e-12:
                raise ValueError("Source auto-power changed under translation")
            out = solve_case(moved, gas, meta, directions, doses, threads)
            cases[label] = dict(
                **out,
                moved_sha256=digest(moved),
                peak_normalized_source_power_error=power_error,
            )
        paired = {
            k: cases["rising"][k] - cases["falling"][k]
            for k in (
                "xHI_volume",
                "xHI_mass",
                "cov_xHI_delta",
                "cov_source_delta",
                "escaped_per_H",
                "remaining_per_H",
            )
        }
        translations[name] = {"cases": cases, "rising_minus_falling": paired}
        logging.getLogger(__name__).info(
            "Seed %s, %s: rising minus falling volume = %.8g",
            meta["seed"],
            name,
            paired["xHI_volume"],
        )
    return dict(**meta, translations=translations)


def summarize(results: list[dict]) -> dict:
    """Average over seeds and over the specified three displacements within each seed."""
    fields = ("xHI_volume", "xHI_mass", "cov_xHI_delta", "cov_source_delta")
    summary = {}
    for title, displacements in (
        ("native", ["native"]),
        ("translated", ["x", "y", "z"]),
    ):
        means = {
            k: [
                float(
                    np.mean(
                        [
                            r["translations"][axis]["rising_minus_falling"][k]
                            for axis in displacements
                        ]
                    )
                )
                for r in results
            ]
            for k in fields
        }
        summary[title] = {
            k: {
                "mean": float(np.mean(v)),
                "min_seed_mean": min(v),
                "max_seed_mean": max(v),
            }
            for k, v in means.items()
        }
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--coeval",
        type=Path,
        nargs="+",
        required=True,
        help="Native folders containing matched_falling and matched_rising",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--directions", type=int, default=96)
    parser.add_argument("--doses", type=int, default=32)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    data = [compare(p, args.directions, args.doses, args.threads) for p in args.coeval]
    if (
        len({r["seed"] for r in data}) != len(data)
        or len({(r["z"], r["N"], r["L"]) for r in data}) != 1
    ):
        raise ValueError(
            "Require distinct seeds at one resolution, redshift and box length"
        )
    write(
        args.output,
        {
            "directions": args.directions,
            "doses": args.doses,
            "threads": args.threads,
            "nH_mean_comoving_cm3": CAMPAIGN_NH,
            "sigma_cm2": CAMPAIGN_SIGMA,
            "exhaustion_tolerance": 1e-7,
            "teacher": solver.build_identity(),
            "trace_boundary": "source_periodic_cube",
            "cov_source_delta": "mean[(S/<S>-1)*(C/<C>-1)]",
            "cov_xHI_delta": "mean[(xHI-<xHI>)*(C/<C>-1)]; xHI_volume=xHI_mass-cov_xHI_delta",
            "displacement": "Both sources translated by N/2 cells along the indicated periodic axis; gas fixed.",
            "comparisons": data,
            "seed_means": summarize(data),
        },
    )
