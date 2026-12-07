"""Export one L256 coeval's slope inputs for matched external-solver runs.

Run from the repository root. The output contains capacity.npy, one source
.npy and a JSON provenance record per case. Photon and hydrogen counts are in
units of the hydrogen content of a mean-density cell.

    python -m research.pc_transfer_emulator.photon_accounting.external_inputs \
        --library /path/to/libpc.so --seed 107031 --redshift 6.5 \
        --arms matched --output fields/seed107031/z6.5
"""

import argparse
import csv
import gzip
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.validate_lagrangian_slope import (
    ROOT,
    SLOPES,
    SRC,
    TEMPLATE,
    Native,
    check,
    sha,
)

from .continuous_history_native import ARCHIVE_TOL, BUDGETS, initial_conditions
from .finite_slope_case import SWEEP, _digest

PROVENANCE = SWEEP.with_suffix("").with_suffix(".json")


def _controls(path: Path, seed: int, z: float, cases: list[str]) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if int(r["seed"]) == seed and float(r["z"]) == z and r["case"] in cases
        ]
    if len(rows) != len(cases) or {r["case"] for r in rows} != set(cases):
        raise ValueError(
            f"Missing or duplicate control at seed {seed}, z={z} in {path}"
        )
    return {r["case"]: r for r in rows}


def _verify(
    hashes: dict[str, tuple[str, str]],
    errors: dict[str, float],
    allow_cross_build: bool,
) -> str:
    """Classify the replay by exact hashes and archived scalar differences."""
    exact = all(actual == expected for actual, expected in hashes.values())
    differences = ", ".join(
        f"{name}: observed={actual} expected={expected}"
        for name, (actual, expected) in hashes.items()
    )
    if not all(np.isfinite(v) and abs(v) <= ARCHIVE_TOL for v in errors.values()):
        raise ValueError(
            f"Native controls differ by more than {ARCHIVE_TOL}: {errors}; {differences}"
        )
    if not exact and not allow_cross_build:
        raise ValueError(
            f"Input hashes differ from the local N128 sweep. {differences}"
        )
    return "exact_local_sweep" if exact else "same_seed_cross_build_scalar_agreement"


def prepare(
    library: Path,
    seed: int,
    z: float,
    arms: list[str],
    output: Path,
    allow_cross_build: bool = False,
    cache: Path | None = None,
) -> None:
    """Write verified source and hydrogen grids for a single seed and redshift."""
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if not arms or set(arms) - {"original", "matched"} or len(set(arms)) != len(arms):
        raise ValueError("Provide each requested arm once")
    cases = [f"{arm}_{slope}" for arm in arms for slope in ("falling", "rising")]
    budget, control = (_controls(p, seed, z, cases) for p in (BUDGETS, SWEEP))
    manifest = json.loads(PROVENANCE.read_text())
    (identity,) = (row for row in manifest["provenance"] if row["seed"] == seed)
    if identity["template_sha256"] != sha(TEMPLATE) or identity[
        "budgets_sha256"
    ] != sha(BUDGETS):
        raise ValueError("The native template or archived photon budgets have changed")
    p = Native(library, 128, SRC, TEMPLATE, ROOT / "src/py21cmfast/_data")
    ic, initial = initial_conditions(p, seed, cache)
    ic_sha = _digest(initial["hires_density"])
    density, evolved = p.box("PerturbedField", True)
    check(p.c.ComputePerturbedField(z, ic, density), "ComputePerturbedField")
    capacity = 1.0 + evolved["density"].astype(np.float64)
    ch = _digest(capacity)
    if not np.all(np.isfinite(capacity) & (capacity > 0)):
        raise ValueError("Invalid hydrogen capacity")
    atoms = capacity.sum(dtype=np.float64)
    baseline = json.loads(TEMPLATE.read_text())["astro_params"]["POP2_ION"]
    output.parent.mkdir(parents=True, exist_ok=True)
    lib_sha = sha(library)
    sweep_sha = sha(SWEEP)
    with TemporaryDirectory(dir=output.parent) as staging:
        dest = Path(staging) / "fields"
        dest.mkdir()
        np.save(dest / "capacity.npy", capacity, allow_pickle=False)
        for case in cases:
            arm, slope = case.split("_")
            archived, ref = budget[case], control[case]
            y = baseline * (
                float(archived["yield_factor"]) if arm == "matched" else 1.0
            )
            pointer, fields = p.source(ic, density, z, SLOPES[slope], y)
            s = fields["n_ion"]
            if not np.all(np.isfinite(s) & (s >= 0)):
                raise ValueError(f"Invalid emitted photons in {case}")
            _, stock = p.ionize(ic, density, pointer, z, 0)
            e = float(s.sum(dtype=np.float64) / atoms)
            v, m = (
                float(stock.mean(dtype=np.float64)),
                float(np.average(stock, weights=capacity)),
            )
            hashes = {
                "source": (_digest(s), ref["source_sha256"]),
                "capacity": (ch, ref["capacity_sha256"]),
                "initial_density": (ic_sha, identity["IC_sha256"]),
            }
            errors = {
                "source_per_H": e - float(ref["emitted_per_H"]),
                "stock_volume": v - float(ref["stock_xV"]),
                "stock_mass": m - float(ref["stock_xM"]),
                "gadi_source_per_H": e
                - float(archived["total_source_photons"])
                / float(archived["total_capacity"]),
                "gadi_capacity_relative": atoms / float(archived["total_capacity"])
                - 1.0,
                "gadi_stock_volume": v - float(archived["es_xHI_volume"]),
                "gadi_stock_mass": m - float(archived["es_xHI_mass"]),
            }
            status = _verify(hashes, errors, allow_cross_build)
            record = {
                "case": case,
                "seed": seed,
                "z": z,
                "grid": 128,
                "initial_grid": 384,
                "box_cMpc": 256,
                "alpha_esc": SLOPES[slope],
                "effective_pop2_ion": y,
                "source_status": status,
                "source_sha256": hashes["source"][0],
                "capacity_sha256": ch,
                "initial_density_sha256": ic_sha,
                "local_reference_sha256": {k: v[1] for k, v in hashes.items()},
                "gadi_source_sha256": archived["source_sha256"],
                "native_library_sha256": lib_sha,
                "template_sha256": identity["template_sha256"],
                "budget_table_sha256": identity["budgets_sha256"],
                "sweep_sha256": sweep_sha,
                "emitted_per_H": e,
                "stock_xV": v,
                "stock_xM": m,
                "scalar_errors": errors,
            }
            np.save(dest / f"{case}.npy", s, allow_pickle=False)
            (dest / f"{case}.json").write_text(
                json.dumps(record, indent=2, allow_nan=False) + "\n"
            )
            logging.getLogger(__name__).info(
                "%s: %s, source=%s, capacity=%s", case, status, hashes["source"][0], ch
            )
        dest.rename(output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library",
        type=Path,
        required=True,
        help="Native shared library (published C ABI)",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--redshift", type=float, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New coeval directory"
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=("matched", "original"),
        default=["matched", "original"],
    )
    parser.add_argument("--initial-cache", type=Path)
    parser.add_argument(
        "--allow-cross-build",
        action="store_true",
        help="Accept a same-seed replay on a different build if stock and budget scalars agree within 1e-5",
    )
    a = parser.parse_args()
    prepare(
        a.library,
        a.seed,
        a.redshift,
        a.arms,
        a.output,
        a.allow_cross_build,
        a.initial_cache,
    )
