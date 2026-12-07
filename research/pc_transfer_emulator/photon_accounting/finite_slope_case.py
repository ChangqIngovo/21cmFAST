"""Replay the finite learned field on a hash-identified matched science-resolution pair."""

import argparse
import csv
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from research.pc_transfer_emulator.gadi_campaign.protocol import (
    MODEL_PATH,
    MODEL_SHA256,
)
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

from .continuous_history_native import BUDGETS, initial_conditions
from .finite_learned import solve_frozen

SWEEP = (
    Path(__file__).with_name("verification") / "continuous_history_native_N128.csv.gz"
)
SLUGS = ("matched_falling", "matched_rising")


def _rows(path: Path, seed: int, z: float) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        selected = [
            row
            for row in csv.DictReader(stream)
            if int(row["seed"]) == seed
            and float(row["z"]) == z
            and row["case"] in SLUGS
        ]
    if len(selected) != 2 or {r["case"] for r in selected} != set(SLUGS):
        raise ValueError(
            f"Missing or duplicate matched pair for seed {seed}, z={z} in {path}"
        )
    return {r["case"]: r for r in selected}


def _digest(grid: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(grid)).hexdigest()


def prepare(work: Path, library: Path, cache: Path | None, seed: int, z: float) -> None:
    """Reconstruct the two sources using the archived yield and validate every native hash."""
    refs = _rows(BUDGETS, seed, z)
    sweep = _rows(SWEEP, seed, z)
    p = Native(library, 128, SRC, TEMPLATE, ROOT / "src/py21cmfast/_data")
    ic, arrays = initial_conditions(p, seed, cache)
    density, evolved = p.box("PerturbedField", True)
    check(p.c.ComputePerturbedField(z, ic, density), "ComputePerturbedField")
    c = 1 + evolved["density"].astype(np.float64)
    ch = _digest(c)
    work.mkdir(parents=True, exist_ok=True)
    baseline = json.loads(TEMPLATE.read_text())["astro_params"]["POP2_ION"]
    cases = {}
    for slug in SLUGS:
        row, control = refs[slug], sweep[slug]
        alpha = SLOPES[slug.split("_")[1]]
        y = baseline * float(row["yield_factor"])
        ptr, sa = p.source(ic, density, z, alpha, y)
        s = sa["n_ion"]
        sh = _digest(s)
        if sh != control["source_sha256"] or ch != control["capacity_sha256"]:
            raise ValueError(
                f"Native source or capacity differs from the measured N128 sweep: {slug}"
            )
        _, stock = p.ionize(ic, density, ptr, z, 0)
        v, m = stock.mean(dtype=float), np.average(stock, weights=c)
        if (
            max(
                abs(v - float(control["stock_xV"])), abs(m - float(control["stock_xM"]))
            )
            > 1e-10
        ):
            raise ValueError(f"Native stock control changed at {slug}")
        np.save(work / f"{slug}.npy", s, allow_pickle=False)
        cases[slug] = {
            "alpha_esc": alpha,
            "effective_pop2_ion": y,
            "yield_factor": float(row["yield_factor"]),
            "source_sha256": sh,
            "gadi_source_sha256": row["source_sha256"],
            "stock_volume": float(v),
            "stock_mass": float(m),
            "gadi_stock_volume": float(row["es_xHI_volume"]),
            "gadi_stock_mass": float(row["es_xHI_mass"]),
            "continuous_volume": float(control["xV"]),
            "continuous_mass": float(control["xM"]),
            "gadi_finite_volume": float(row["pc_xHI_volume"]),
            "gadi_finite_mass": float(row["pc_xHI_mass"]),
        }
    np.save(work / "capacity.npy", c, allow_pickle=False)
    write(
        work / "inputs.json",
        {
            "seed": seed,
            "z": z,
            "grid": 128,
            "box_cMpc": 256,
            "IC_sha256": _digest(arrays["hires_density"]),
            "capacity_sha256": ch,
            "library_sha256": sha(library),
            "template_sha256": sha(TEMPLATE),
            "budgets_sha256": sha(BUDGETS),
            "sweep_sha256": sha(SWEEP),
            "cases": cases,
        },
    )


def _score(work: Path, case: str, threads: int) -> None:
    """Run the repository's frozen readout on one verified native subcase."""
    meta = json.loads((work / "inputs.json").read_text())
    c = np.load(work / "capacity.npy", mmap_mode="r", allow_pickle=False)
    s = np.load(work / f"{case}.npy", mmap_mode="r", allow_pickle=False)
    ref = _rows(SWEEP, meta["seed"], meta["z"])[case]
    if _digest(s) != ref["source_sha256"] or _digest(c) != ref["capacity_sha256"]:
        raise ValueError("Input source/capacity checksum mismatch")
    receipt = work / f"{case}_result.json"
    destination = work / f"{case}_finite_xHI.npy"
    if receipt.exists() and destination.exists():
        previous = json.loads(receipt.read_text())
        old_field = np.load(destination, mmap_mode="r", allow_pickle=False)
        if (
            previous["source_sha256"] == ref["source_sha256"]
            and previous["capacity_sha256"] == ref["capacity_sha256"]
            and previous["model_sha256"] == MODEL_SHA256
            and previous["field_sha256"] == _digest(old_field)
            and previous.get("redshift") == meta["z"]
            and previous.get("box_cMpc") == meta["box_cMpc"]
        ):
            return
    field, audit = solve_frozen(
        s,
        c,
        redshift=meta["z"],
        box_len=meta["box_cMpc"],
        threads=threads,
        model_path=ROOT / MODEL_PATH,
        expected_sha256=MODEL_SHA256,
    )
    np.save(work / f"{case}_finite_xHI.npy", field, allow_pickle=False)
    v, m = float(field.mean()), float(np.average(field, weights=c))
    row = meta["cases"][case]
    scalars = {
        k: audit[k]
        for k in (
            "emitted",
            "absorbed",
            "escaped",
            "unprocessed",
            "total_capacity",
            "relative_ledger",
            "model_sha256",
        )
    }
    write(
        work / f"{case}_result.json",
        dict(
            **scalars,
            volume=v,
            mass=m,
            field_sha256=_digest(field),
            source_sha256=_digest(s),
            capacity_sha256=_digest(c),
            threads=threads,
            redshift=meta["z"],
            box_cMpc=meta["box_cMpc"],
            delta_to_gadi_volume=v - row["gadi_finite_volume"],
            delta_to_gadi_mass=m - row["gadi_finite_mass"],
        ),
    )


def score(work: Path, case: str, threads: int) -> None:
    """Serialize identical requests and accept only complete, hash-matched field outputs."""
    with (work / f"{case}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _score(work, case, threads)


def export(work: Path, output: Path, field_archive: Path | None = None) -> None:
    """Assemble scalar contrasts and the provenance of the local and Gadi fields."""
    meta = json.loads((work / "inputs.json").read_text())
    if sha(BUDGETS) != meta["budgets_sha256"] or sha(SWEEP) != meta["sweep_sha256"]:
        raise ValueError("Comparison tables changed since input generation")
    gadi = _rows(BUDGETS, meta["seed"], meta["z"])
    meta["finite_model_path"] = str(MODEL_PATH)
    meta["finite_reference"] = (
        "research.pc_analytic.packed_reference.solve (96 directions, 32 doses)"
    )
    cases = meta["cases"]
    fields = {}
    for slug in SLUGS:
        r = json.loads((work / f"{slug}_result.json").read_text())
        if (
            r["source_sha256"] != meta["cases"][slug]["source_sha256"]
            or r["capacity_sha256"] != meta["capacity_sha256"]
            or r["model_sha256"] != MODEL_SHA256
            or r.pop("redshift", meta["z"]) != meta["z"]
            or r.pop("box_cMpc", meta["box_cMpc"]) != meta["box_cMpc"]
        ):
            raise ValueError("Finite scores do not belong to this native pair")
        field = np.load(
            work / f"{slug}_finite_xHI.npy", mmap_mode="r", allow_pickle=False
        )
        if _digest(field) != r["field_sha256"]:
            raise ValueError("Finite output checksum mismatch")
        fields[slug] = field
        row = gadi[slug]
        cases[slug]["gadi_budget"] = {
            k: float(row[key])
            for k, key in {
                "absorbed": "pc_absorbed_photons",
                "escaped": "pc_escaped_photons",
                "unprocessed": "pc_unresolved_photons",
                "emitted": "total_source_photons",
                "total_capacity": "total_capacity",
                "relative_ledger": "pc_relative_ledger",
            }.items()
        }
        cases[slug]["finite_learned"] = r
        for label in ("gadi_budget", "finite_learned"):
            b = cases[slug][label]
            b["escaped_per_H"] = b["escaped"] / b["total_capacity"]
            b["unprocessed_per_H"] = b["unprocessed"] / b["total_capacity"]
    f, r = (meta["cases"][k] for k in SLUGS)

    def contrast(model: str, weight: str) -> float:
        return (
            r["finite_learned"][weight] - f["finite_learned"][weight]
            if model == "finite_learned"
            else r[f"{model}_{weight}"] - f[f"{model}_{weight}"]
        )

    meta["rising_minus_falling"] = {
        model: {w: contrast(model, w) for w in ("volume", "mass")}
        for model in (
            "stock",
            "gadi_stock",
            "continuous",
            "gadi_finite",
            "finite_learned",
        )
    }
    delta = meta["rising_minus_falling"]
    for paired in delta.values():
        paired["cov_xHI_delta"] = paired["mass"] - paired["volume"]
    for family, budget in (
        ("gadi_finite", "gadi_budget"),
        ("finite_learned", "finite_learned"),
    ):
        for key in ("escaped_per_H", "unprocessed_per_H"):
            delta[family][key] = r[budget][key] - f[budget][key]
    meta["finite_minus_gadi_contrast"] = {
        key: delta["finite_learned"][key] - delta["gadi_finite"][key]
        for key in ("volume", "mass")
    }
    if field_archive is not None:
        field_archive.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=field_archive.parent, delete=False) as temp:
            pending = Path(temp.name)
            try:
                np.savez_compressed(
                    temp,
                    metadata=json.dumps(meta, sort_keys=True, allow_nan=False),
                    **fields,
                )
            except BaseException:
                pending.unlink(missing_ok=True)
                raise
        pending.replace(field_archive)
        meta["field_archive_sha256"] = sha(field_archive)
    write(output, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score", "report"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=107031)
    parser.add_argument("--z", type=float, default=6.5)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--initial-cache", type=Path)
    parser.add_argument("--case", choices=SLUGS)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--fields", type=Path, help="Write the two neutral grids as a compressed NPZ"
    )
    args = parser.parse_args()
    if args.stage == "prepare":
        if args.library is None:
            parser.error("prepare requires --library")
        prepare(args.work, args.library, args.initial_cache, args.seed, args.z)
    elif args.stage == "score":
        if args.case is None:
            parser.error("score requires --case")
        score(args.work, args.case, args.threads)
    else:
        if args.output is None:
            parser.error("report requires --output")
        export(args.work, args.output, args.fields)
