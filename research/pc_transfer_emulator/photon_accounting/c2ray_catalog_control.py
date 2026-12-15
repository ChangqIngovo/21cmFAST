"""Compare independent C²-Ray source catalogs to a completed matched pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import struct
from pathlib import Path

import numpy as np

from research.c2ray_teacher import build, runner

from . import c2ray_catalog as catalog
from . import c2ray_original as control

INPUT_RTOL = 2e-12


def _digest(root):
    files = {
        p.relative_to(root).as_posix(): build.sha256(p)
        for p in sorted(root.rglob("*.dat"))
    }
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _relative(actual, expected):
    """Check individual entries including exact support, without a fitted scale."""
    if (
        actual.shape != expected.shape
        or not np.isfinite(actual).all()
        or not np.isfinite(expected).all()
        or np.any(expected < 0)
        or np.any(actual < 0)
        or np.any((actual == 0) != (expected == 0))
    ):
        raise ValueError("Incompatible physical data, index count or zero support")
    nz = expected != 0
    return float(np.max(abs(actual[nz] / expected[nz] - 1), initial=0))


def _audit_inputs(folder, binary, manifest):
    """Decode the old binary only after the independent catalogs have been sealed."""
    with (folder / "history.dat").open() as stream:
        shape = tuple(map(int, stream.readline().split()))
        initial = np.array(stream.readline().split(), dtype=float)
        times = np.loadtxt(stream, ndmin=2)
    n, count, sources = shape
    if (
        shape
        != (manifest["dimension"], manifest["step_count"], manifest["source_count"])
        or times.shape != (count, 4)
        or initial.shape != (6,)
    ):
        raise ValueError("Wrong catalog geometry or clock")
    grid = np.indices((n,) * 3).reshape(3, -1).T + 1
    rows = []
    with binary.open("rb") as stream:
        if stream.read(8) != b"C2RTHHE2" or struct.unpack("<4i", stream.read(16)) != (
            *shape,
            1,
        ):
            raise ValueError("Unexpected pilot input header")
        base = np.fromfile(stream, "<f8", 8)
        if not np.array_equal(base[6:], [50000, 1]):
            raise ValueError("Unexpected SED or clumping")
        init_error = _relative(initial, base[:6])
        sites = np.fromfile(stream, "<i4", 3 * sources).reshape(sources, 3)
        if (
            np.any(sites < 1)
            or np.any(sites > n)
            or len(np.unique(sites, axis=0)) != sources
        ):
            raise ValueError("Invalid pilot source positions")
        for j in range(count + 1):
            gas = np.loadtxt(folder / f"gas{j:03d}.dat", ndmin=2)
            if gas.shape != (n**3, 4) or not np.array_equal(gas[:, :3], grid):
                raise ValueError(f"Wrong gas coordinates at step {j}")
            time_error, rate_error = init_error, 0.0
            if j:
                timing = np.fromfile(stream, "<f8", 3)
                time_error = _relative(times[j - 1, :3], timing)
                if times[j - 1, 3] != manifest["steps"][j - 1]["redshift_end"]:
                    raise ValueError(f"Wrong endpoint at step {j}")
            density = np.fromfile(stream, "<f8", n**3).reshape((n,) * 3, order="F")
            gas_error = _relative(gas[:, 3], density.ravel())
            if j:
                with (folder / f"s{j:03d}" / "test_sources.dat").open() as f:
                    if int(f.readline()) != sources:
                        raise ValueError(f"Wrong source count at step {j}")
                    table = np.loadtxt(f, ndmin=2)
                if table.shape != (sources, 4) or not np.array_equal(
                    table[:, :3], sites
                ):
                    raise ValueError(f"Wrong source positions at step {j}")
                rate_error = _relative(table[:, 3], np.fromfile(stream, "<f8", sources))
            rows.append(
                {
                    "step": j,
                    "clock_or_initial": time_error,
                    "density": gas_error,
                    "luminosity": rate_error,
                }
            )
        if stream.read(1):
            raise ValueError("Trailing pilot input data")
    return rows


def _audit_reader(folder, dest, state):
    """Check what the original Fortran reader actually loaded on each step."""
    path = dest / "native_diagnostics/sources_read.dat"
    data = np.loadtxt(path, ndmin=2)
    count = len(state["steps"])
    if data.shape[1] != 5 or len(data) % count:
        raise ValueError("Truncated C²-Ray source readback")
    errors = []
    for j, actual in enumerate(np.split(data, count), 1):
        expected = np.loadtxt(
            folder / f"s{j:03d}" / "test_sources.dat", skiprows=1, ndmin=2
        )
        if not np.all(actual[:, 0] == j) or not np.array_equal(
            actual[:, 1:4], expected[:, :3]
        ):
            raise ValueError(f"C²-Ray read different source positions at step {j}")
        rate_error = _relative(actual[:, 4], expected[:, 3])
        gas = np.loadtxt(folder / f"gas{j:03d}.dat", ndmin=2)
        gas_error = _relative(
            state["fields"]["density_total_cm3"][j - 1].ravel(), gas[:, 3]
        )
        errors.append({"step": j, "density": gas_error, "luminosity": rate_error})
    return errors


def _maximum(rows):
    return max(value for r in rows for key, value in r.items() if key != "step")


def run(*, pilot, upstream, output, workers=32):
    """Reconstruct from raw archives, audit inputs and run only the catalog side."""
    pilot = Path(pilot).resolve()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    root = output / "catalogs"
    # The only pilot datum used in preparation is the location of the raw
    # archives. Each archive must match a digest in the independent audit.
    matched = Path(control._load(pilot / "pair.json")["matched"])
    config = catalog.generate(matched, root)
    digests = {a: _digest(root / a) for a in catalog.ARMS}
    audit_path = output / "input_audit.json"
    audit = {
        "matched": str(matched),
        "config": config,
        "catalog_sha256": digests,
        "relative_tolerance": INPUT_RTOL,
        "passed": False,
        "input_comparison": {},
        "reader_comparison": {},
    }
    runner._write_json(audit_path, audit)
    try:
        cases, pair, report = control._read_pilot(pilot, workers)
        for arm, (binary, manifest, _, _) in cases.items():
            control._require(manifest, **config)
            audit["input_comparison"][arm] = _audit_inputs(root / arm, binary, manifest)
        audit["max_input_relative_error"] = max(
            _maximum(rows) for rows in audit["input_comparison"].values()
        )
        runner._write_json(audit_path, audit)
        if audit["max_input_relative_error"] > INPUT_RTOL:
            raise ValueError(
                "Physical inputs differ. See input_audit.json before running RT"
            )
        executable = control._build_original(
            Path(upstream),
            output / "build",
            config,
            control._load(pilot / "build/build_manifest.json"),
            catalog=True,
        )

        def execute(arm, dest):
            folder = root / arm
            if _digest(folder) != digests[arm]:
                raise ValueError("Catalog changed before transport")
            state, timing = runner._launch(executable, folder, dest, workers)
            if _digest(folder) != digests[arm]:
                raise ValueError("Catalog changed during transport")
            audit["reader_comparison"][arm] = _audit_reader(folder, dest, state)
            audit["max_reader_relative_error"] = max(
                _maximum(rows) for rows in audit["reader_comparison"].values()
            )
            if audit["max_reader_relative_error"] > INPUT_RTOL:
                raise ValueError(f"C²-Ray readback mismatch for {arm}")
            audit["passed"] = len(audit["reader_comparison"]) == len(catalog.ARMS)
            runner._write_json(audit_path, audit)
            return state, timing, digests[arm]

        return control._compare_runs(
            pilot, output, workers, cases, pair, report, execute, audit=audit
        )
    except Exception as error:
        audit["error"] = str(error)
        runner._write_json(audit_path, audit)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("pilot", "upstream", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=32)
    logging.basicConfig(level=logging.INFO)
    result = run(**vars(parser.parse_args()))
    print(json.dumps({k: v for k, v in result.items() if k != "arms"}, allow_nan=False))


if __name__ == "__main__":
    main()
