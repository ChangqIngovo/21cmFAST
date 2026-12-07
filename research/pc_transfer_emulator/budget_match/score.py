"""Score stock ES and independent finite-opacity PC coevals at fixed density."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np

from research.pc_analytic.packed_reference import solve
from research.pc_field_emulator import evaluation
from research.pc_transfer_emulator.budget_match import native, spectra as powers
from research.pc_transfer_emulator.causal_opaque.series import implementation_hash
from research.pc_transfer_emulator.fesc_validation.native import read_native_timing
from research.pc_transfer_emulator.fesc_validation.protocol import SCENARIOS, SEEDS, redshifts
from research.pc_transfer_emulator.native_replay import replay as stock
from research.pc_transfer_emulator.validated.run import write


def _checksum(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def _load(path, receipt):
    with np.load(path, allow_pickle=False) as data:
        fields = {key: data[key] for key in stock.DTYPES}
    if (any(a.shape != (128,) * 3 or a.dtype != np.dtype(stock.DTYPES[k])
            or not np.all(np.isfinite(a)) for k, a in fields.items())
            or np.any(fields["s"] < 0) or np.any(fields["c"] <= 0)
            or np.any((fields["x"] < 0) | (fields["x"] > 1))
            or stock.fingerprint(fields) != receipt["array_sha256"]):
        raise ValueError(f"Invalid grid or array fingerprint in {path}")
    return fields


def _total(a):
    return np.sum(a, dtype=np.longdouble)


def compare(fields, z, threads, box=256.):
    """Return dimensionless H atom and emitted photon inventories on the same grid."""
    x = np.asarray(fields["x"], dtype=np.float64)
    source, capacity = fields["s"], fields["c"]
    pc, audit = solve(source, capacity, box_len=box, redshift=z, threads=threads)
    atoms, emitted = _total(capacity), _total(source)
    es_ions = _total(capacity * (1. - x))
    if (not audit["complete"] or audit["emitted"] != float(emitted)
            or audit["relative_photon_residual"] > 1.e-10):
        raise ValueError("PC photon inventory differs from its input or has not closed")
    return dict(
        mean_source=float(emitted / x.size), total_capacity=float(atoms), total_source_photons=float(emitted),
        es_xHI_mass=float(_total(capacity * x) / atoms), pc_xHI_mass=float(_total(capacity * pc) / atoms),
        es_xHI_volume=float(np.mean(x)), pc_xHI_volume=float(np.mean(pc)),
        field_MAE=float(np.mean(np.abs(x - pc))),
        es_inferred_ionized_atoms=float(es_ions),
        es_ionized_atoms_over_emitted=float(es_ions / emitted) if emitted else None,
        pc_absorbed_photons=audit["absorbed"], pc_escaped_photons=audit["escaped_photons"],
        pc_unresolved_photons=audit["unresolved_photons"], pc_relative_ledger=audit["relative_photon_residual"],
        pc_absorbed_over_emitted=float(audit["absorbed"] / emitted) if emitted else None,
        spectra={"ES": powers.spectra(x, capacity, box), "PC": powers.spectra(pc, capacity, box)},
    )


def _inputs(records, output, seed, z):
    prepared = {}
    for scenario, (folder, run) in records.items():
        path, info = native._coeval(folder, run, z)
        arm = scenario.removeprefix("fid_")
        prepared["original_" + arm] = path, info, None
    for scenario in native.SLOPES:
        arm = scenario.removeprefix("fid_")
        folder = output / "native" / scenario / f"seed{seed}" / f"z{z:g}"
        match = native.read_match(folder)
        info = json.loads((folder / "stock_receipt.json").read_text())
        orig = prepared["original_" + arm][1]
        target = prepared["original_flat"][1]
        if (match["original_archive_sha256"] != orig["archive_sha256"]
                or match["target_archive_sha256"] != target["archive_sha256"]
                or match["initial_density_sha256"] != target["initial_density_sha256"]
                or match["scenario"] != scenario or match["seed"] != seed or match["z"] != z
                or info["identity"]["native_runtime"] != orig["identity"]["native_runtime"]):
            raise ValueError(f"Matched coeval used different native inputs at {folder}")
        prepared["matched_" + arm] = folder / "native.npz", info, match
    return prepared


def _score_epoch(records, output, seed, z, threads, implementation):
    dest = output / "scores" / f"seed{seed}" / f"z{z:g}.json"
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepared = _inputs(records, output, seed, z)
        target = prepared["original_flat"][1]
        ic, capacity_hash = target["initial_density_sha256"], target["array_sha256"]["c"]
        if any(info["initial_density_sha256"] != ic or info["array_sha256"]["c"] != capacity_hash
               for _, info, _ in prepared.values()):
            raise ValueError("Comparisons require identical initial conditions and evolved densities")
        identity = dict(seed=seed, z=z, threads=threads, implementation_sha256=implementation,
                        initial_density_sha256=ic, capacity_sha256=capacity_hash,
                        shell_implementation_sha256=stock.digest(Path(evaluation.__file__)),
                        inputs_sha256=_checksum({key: [info, match] for key, (_, info, match) in prepared.items()}))
        if dest.exists():
            cached = json.loads(dest.read_text())
            seal = cached.pop("score_sha256", None)
            if seal != _checksum(cached) or any(cached[k] != v for k, v in identity.items()):
                raise ValueError(f"Damaged or stale score at {dest}")
            return
        fields = {key: _load(path, receipt) for key, (path, receipt, _) in prepared.items()}
        target_mean = float(np.mean(fields["original_flat"]["s"], dtype=np.float64))
        cases = {}
        for name, (_, receipt, match) in prepared.items():
            if match is not None:
                orig = fields[name.replace("matched_", "original_", 1)]["s"]
                measured = native.measure_match(orig, fields[name]["s"], target_mean)
                if any(match[k] != v for k, v in measured.items()):
                    raise ValueError(f"Matched-source diagnostics differ at {name} seed={seed} z={z:g}")
            result = compare(fields[name], z, threads)
            result.update(native_sha256=receipt["archive_sha256"], source_sha256=receipt["array_sha256"]["s"])
            if match is not None:
                result["match"] = match
            cases[name] = result
        row = dict(**identity, cases=cases)
        write(dest, dict(**row, score_sha256=_checksum(row)))
        print(f"Scored 5 ES/PC pairs at seed={seed} z={z:g}", flush=True)


def run(prior, output, seed, shard=0, shards=1, threads=32):
    epochs = redshifts()
    if seed not in SEEDS or not 0 <= shard < shards <= len(epochs) or threads < 1:
        raise ValueError("Expected a campaign seed, a nonempty redshift shard and positive threads")
    runs = {}
    for scenario in ("fid_flat", *native.SLOPES):
        folder = prior / "native" / scenario / f"seed{seed}"
        read_native_timing(folder, seed, **SCENARIOS[scenario])
        run_record = json.loads((folder / "native_run.json").read_text())
        if runs and run_record["identity"]["native_runtime"] != runs["fid_flat"][1]["identity"]["native_runtime"]:
            raise ValueError("Original slope and reference runs used different native runtimes")
        runs[scenario] = folder, run_record
    implementation = implementation_hash()
    for z in epochs[shard::shards]:
        _score_epoch(runs, output, seed, z, threads, implementation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--threads", type=int, default=32)
    run(**vars(parser.parse_args()))
