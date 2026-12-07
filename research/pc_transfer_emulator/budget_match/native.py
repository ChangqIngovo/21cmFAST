"""Rerun stock ES with the fid_flat escaped photon budget at each redshift.

For the frozen L-INTEGRAL, ACG-only model POP2_ION multiplies both the
conditional and unconditional n_ion integrals. The fesc cap and halo weighting
are unchanged. The resulting redshift-dependent yields define separate
coeval controls, rather than a time-dependent stellar evolution model.
"""
import argparse
import fcntl
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research.pc_transfer_emulator.fesc_validation.native import GEOMETRY, read_native_timing
from research.pc_transfer_emulator.fesc_validation.protocol import SCENARIOS, SEEDS, redshifts
from research.pc_transfer_emulator.native_replay import replay as stock

SLOPES = ("fid_falling", "fid_rising")
BUDGET_RTOL = 1e-6
SHAPE_RTOL = 1e-5


def _json(path):
    return json.loads(path.read_text())


def _mean(source):
    if not np.isfinite(source).all() or (source < 0).any():
        raise ValueError("Invalid escaped photon source")
    return float(np.mean(source, dtype=np.float64))


def yield_factor(original, target):
    if min(original, target) < 0 or not all(map(math.isfinite, (original, target))):
        raise ValueError("Invalid source means")
    if original == target:
        return 1.
    if min(original, target) == 0:
        raise ValueError("A positive yield cannot match exactly one zero budget")
    return target / original


def measure_match(original, matched, target_mean):
    if original.shape != matched.shape:
        raise ValueError("Changed source grid geometry")
    before, after = _mean(original), _mean(matched)
    factor = yield_factor(before, target_mean)
    expected = np.asarray(original, dtype=np.float64) * factor
    shape_difference = float(np.mean(np.abs(matched - expected), dtype=np.float64))
    if target_mean == 0:
        budget_error = float(after != 0)
        shape_error = float(shape_difference != 0)
    else:
        budget_error = abs(after - target_mean) / target_mean
        shape_error = shape_difference / target_mean
    result = dict(budget_target_mean=target_mean, budget_original_mean=before,
                  budget_matched_mean=after, budget_relative_error=budget_error,
                  source_shape_relative_l1=shape_error, yield_factor=factor)
    _check_errors(result)
    return result


def _check_errors(result):
    for key, tolerance in (("budget_relative_error", BUDGET_RTOL),
                           ("source_shape_relative_l1", SHAPE_RTOL)):
        if not 0 <= result[key] <= tolerance:
            raise ValueError(f"Matched coeval failed {key}: {result[key]} > {tolerance}")


def _coeval(folder, series, z):
    path = folder / f"z{z:g}.npz"
    receipt = _json(path.with_suffix(".json"))
    if (receipt["z"] != z or receipt["identity"] != series["identity"]
            or receipt["initial_density_sha256"] != series["initial_density_sha256"]
            or receipt["archive_sha256"] != stock.digest(path)):
        raise ValueError(f"Invalid native coeval at {path}")
    return path, receipt


def read_match(folder):
    """Verify the published stock coeval, native run receipt and measured tolerances."""
    folder = Path(folder)
    result = _json(folder / "match.json")
    receipt_path = folder / "stock_receipt.json"
    receipt = _json(receipt_path)
    expected_astro = dict(F_ESC10_ACG=SCENARIOS[result["scenario"]]["log10_fesc10"],
                          ALPHA_ESC=SCENARIOS[result["scenario"]]["alpha_esc"],
                          POP2_ION=result["effective_pop2_ion"])
    identity = receipt["identity"]
    if (result["scenario"] not in SLOPES or result["reference"] != "fid_flat"
            or receipt["archive_sha256"] != result["archive_sha256"]
            or stock.digest(receipt_path) != result["stock_receipt_sha256"]
            or stock.digest(folder / "native.npz") != result["archive_sha256"]
            or receipt["z"] != result["z"] or identity["seed"] != result["seed"]
            or identity["geometry"] != GEOMETRY or identity["astro_overrides"] != expected_astro
            or identity["native_template_sha256"] != stock.TEMPLATE_SHA
            or receipt["initial_density_sha256"] != result["initial_density_sha256"]):
        raise ValueError(f"Invalid matched native archive or provenance at {folder}")
    target = result["budget_target_mean"]
    factor = yield_factor(result["budget_original_mean"], target)
    with np.load(folder / "native.npz", allow_pickle=False) as data:
        actual = _mean(data["s"])
    error = abs(actual - target) / target if target > 0 else float(actual != 0)
    if (actual != result["budget_matched_mean"] or factor != result["yield_factor"]
            or error != result["budget_relative_error"]
            or result["effective_pop2_ion"] != _json(stock.TEMPLATE)["astro_params"]["POP2_ION"] * factor):
        raise ValueError(f"Stored photon budget or effective yield differs at {folder}")
    _check_errors(result)
    return result


def _match_epoch(output, scenario, seed, z, records, base_yield):
    original_folder, original_series = records[scenario]
    target_folder, target_series = records["fid_flat"]
    original_path, original_info = _coeval(original_folder, original_series, z)
    target_path, target_info = _coeval(target_folder, target_series, z)
    dest = output / "native" / scenario / f"seed{seed}" / f"z{z:g}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = dict(seed=seed, z=z, scenario=scenario, reference="fid_flat",
                    original_archive_sha256=original_info["archive_sha256"],
                    target_archive_sha256=target_info["archive_sha256"],
                    initial_density_sha256=original_info["initial_density_sha256"])
    with (dest.parent / f"z{z:g}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            result = read_match(dest)
            if not all(result[k] == v for k, v in expected.items()):
                raise ValueError(f"Cached match used different inputs at {dest}")
            return result

        with np.load(original_path, allow_pickle=False) as orig, np.load(target_path, allow_pickle=False) as target:
            source = orig["s"]
            c = orig["c"]
            if not np.array_equal(c, target["c"]):
                raise ValueError("Reference density and slope-arm density differ")
            target_mean = _mean(target["s"])
        effective_yield = base_yield * yield_factor(_mean(source), target_mean)
        params = dict(original_series["identity"]["astro_overrides"], POP2_ION=effective_yield)
        with TemporaryDirectory(prefix=f".z{z:g}-", dir=dest.parent) as tmp:
            stage = Path(tmp) / "stage"
            stockdir = Path(tmp) / "coeval"
            stock.replay(seed, GEOMETRY["dimension"], GEOMETRY["highres_dimension"],
                         GEOMETRY["box_len"], [z], stockdir, astro_overrides=params)
            run = _json(stockdir / "native_run.json")
            if (run["initial_density_sha256"] != expected["initial_density_sha256"]
                    or run["identity"] != dict(original_series["identity"], astro_overrides=params)):
                raise ValueError("Regenerated native run differs in IC, runtime, geometry or parameters")
            path, receipt = _coeval(stockdir, run, z)
            with np.load(path, allow_pickle=False) as data:
                if not np.array_equal(c, data["c"]):
                    raise ValueError("Regeneration changed the evolved density")
                metrics = measure_match(source, data["s"], target_mean)
            stage.mkdir()
            path.rename(stage / "native.npz")
            receipt_path = stage / "stock_receipt.json"
            path.with_suffix(".json").rename(receipt_path)
            result = dict(**expected, **metrics, effective_pop2_ion=effective_yield,
                          archive_sha256=receipt["archive_sha256"],
                          stock_receipt_sha256=stock.digest(receipt_path))
            (stage / "match.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            read_match(stage)
            stage.rename(dest)
            return result


def generate(prior, output, seed, shard=0, shards=1):
    from research.pc_native_rt.workflow import _runtime_identity

    epochs = list(redshifts())
    if seed not in SEEDS or not 0 <= shard < shards <= len(epochs):
        raise ValueError("Expected a campaign seed and a nonempty redshift shard")
    if stock.digest(stock.TEMPLATE) != stock.TEMPLATE_SHA:
        raise ValueError("Changed stock template")
    base_yield = _json(stock.TEMPLATE)["astro_params"]["POP2_ION"]
    runtime = _runtime_identity()
    records = {}
    for scenario in ("fid_flat", *SLOPES):
        folder = prior / "native" / scenario / f"seed{seed}"
        read_native_timing(folder, seed, **SCENARIOS[scenario])
        record = _json(folder / "native_run.json")
        ic = record["initial_density_sha256"]
        if (record["identity"]["native_runtime"] != runtime
                or (records and records["fid_flat"][1]["initial_density_sha256"] != ic)):
            raise ValueError(f"Different initial condition or native runtime at {folder}")
        records[scenario] = folder, record

    for z in epochs[shard::shards]:
        for scenario in SLOPES:
            result = _match_epoch(output, scenario, seed, z, records, base_yield)
            print(f"{scenario} seed={seed} z={z:g} yield_factor={result['yield_factor']:.8g} "
                  f"budget_error={result['budget_relative_error']:.3g} "
                  f"shape_error={result['source_shape_relative_l1']:.3g}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prior", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--seed", required=True, type=int)
    cli.add_argument("--shard", type=int, default=0)
    cli.add_argument("--shards", type=int, default=1)
    generate(**vars(cli.parse_args()))
