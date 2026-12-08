"""Test closed-budget candidates on the original and matched native coeval fields."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from research.pc_analytic import packed_reference
from research.pc_transfer_emulator.budget_match import score as old, spectra as fft
from research.pc_transfer_emulator.fesc_validation.native import read_native_timing
from research.pc_transfer_emulator.fesc_validation.protocol import MODEL_SHA256, SCENARIOS, SEEDS, redshifts
from research.pc_transfer_emulator.validated.run import write

METHODS = ("stock_ES", "finite_PC", "global_budget_ES", "periodic", "finite_learned", "continuous_budget_ES")
CANDIDATES = METHODS[2:]
CASES = ("original_flat", "original_falling", "original_rising", "matched_falling", "matched_rising")
TARGETS = (.90, .75, .50, .25, .10)
# A small sign at saturation should not dominate the count. Export all signed differences as well.
MIN_SLOPE_EFFECT = .01
# Absolute error in the difference of two volume-weighted neutral fractions.
SLOPE_RESPONSE_TOL = .01
STRICT_POWER_TOL = .01
MASS_TOL = 1e-5  # absolute fraction of the total H inventory (includes native float32 rounding)
LEDGER_TOL = 1e-9  # fraction of emitted photons
ENDPOINT_REPORT = Path("endpoint_replay") / "seed105242_z6.json"


def read_sealed(path):
    value = json.loads(path.read_text())
    if value.pop("score_sha256", None) != old._checksum(value):
        raise ValueError(f"Score checksum failed at {path}")
    return value


def replay_endpoint(work, archive, model, threads):
    from . import endpoint_replay

    rec = dict(archive=str(archive), commit=work.name, seed=105242, z=6., model_sha256=MODEL_SHA256)
    if archive.exists():
        fields, provenance = endpoint_replay.fields_from_archive(archive)
        rec.update(endpoint_replay.evaluate(fields, provenance, model, MODEL_SHA256, threads), status="scored")
    else:
        rec["status"] = "archive_unavailable"
    write(work/ENDPOINT_REPORT, dict(**rec, score_sha256=old._checksum(rec)))
    print(f"Historical endpoint {rec['status']}: {work/ENDPOINT_REPORT}", flush=True)


def endpoint_summary(work):
    rec = read_sealed(work/ENDPOINT_REPORT)
    if (rec["commit"], rec["seed"], rec["z"], rec["model_sha256"]) != (work.name, 105242, 6., MODEL_SHA256):
        raise ValueError("Unexpected historical endpoint replay identity")
    out = {k:rec[k] for k in ("status", "archive", "seed", "z", "model_sha256")}
    out.update(path=str(ENDPOINT_REPORT), historical_failure_reproduced=None, finite_strict_pass=None,
               endpoint_repair_verified=None)
    if rec["status"] == "archive_unavailable":
        return out
    if rec["status"] != "scored" or not rec["campaign_model"]:
        raise ValueError("Invalid historical endpoint replay status or frozen model")
    base, finite = rec["baseline_projection"], rec["finite_readout"]
    reproduced = rec["reproduces_historical_teacher_scalars"] and not base["strict_pass"] and base["false_saturation"]
    out.update(historical_failure_reproduced=reproduced, finite_strict_pass=finite["strict_pass"],
               finite_strict_failures=finite["strict_failures"], finite_false_saturation=finite["false_saturation"],
               endpoint_repair_verified=reproduced and finite["strict_pass"])
    return out


def statistics(field, c, s, truth):
    field = np.asarray(field, dtype=np.float64)
    if (field.shape != c.shape or not np.isfinite(field).all() or np.min(field) < 0 or np.max(field) > 1):
        raise ValueError("Invalid predicted neutral fraction")
    cap, emitted = old._total(c), old._total(s)
    target, ions = min(emitted, cap), old._total(c * (1. - field))
    core_t, core_p = truth > .9, field > .9
    tp = int(np.count_nonzero(core_t & core_p))
    fp = int(np.count_nonzero(core_p)) - tp
    fn = int(np.count_nonzero(core_t)) - tp
    err = float((ions - target) / cap)
    neutral = old._total(c * field)
    return dict(xHI_volume=float(field.mean()), xHI_mass=float(neutral / cap), mean_B=float(neutral/c.size),
                emitted_photons=float(emitted), total_capacity=float(cap),
                inferred_ionized_atoms=float(ions), closed_target_ions=float(target),
                closed_surplus=float(emitted - target), signed_mass_error_vs_closed=err,
                closed_mass_within_tolerance=abs(err) <= MASS_TOL,
                signed_inventory_error_per_emitted=float((ions-target)/emitted) if emitted else None,
                ions_per_emitted=float(ions / emitted) if emitted else None,
                MAE_vs_finite=float(np.mean(np.abs(field-truth))),
                phase_disagreement_vs_finite=float(np.mean((field > .5) != (truth > .5))),
                core_tp=tp, core_fp=fp, core_fn=fn, core_teacher=tp+fn, core_predicted=tp+fp,
                core_recall=tp/(tp+fn) if tp+fn else None, core_precision=tp/(tp+fp) if tp+fp else None,
                core_precision_recall_pass=(tp >= .95*(tp+fn) and tp >= .95*(tp+fp)),
                false_saturation=bool(np.any(truth) and not np.any(field)),
                missed_saturation=bool(not np.any(truth) and np.any(field)))


def primary_power(mine, reference, primary, mean_b, reference_mean_b):
    """Compare Δ²_B and Δ²_B/<B>² on exactly the same occupied primary shells."""
    target = np.asarray(reference)[primary]
    p = np.asarray(mine)[primary]
    valid = target > 0
    ratios = p[valid] / target[valid]
    raw_error = abs(ratios-1.)
    means_defined = reference_mean_b > 0 and mean_b > 0
    normalized = ratios * (reference_mean_b/mean_b)**2 if means_defined else np.array([])
    norm_error = abs(normalized-1.)
    total, raw_n, norm_n = len(target), len(raw_error), len(norm_error)

    def passes_5pct(values):
        # Comparing ratios directly includes both representable boundary values.
        return bool(total and len(values) == total and np.all((values >= .95) & (values <= 1.05)))

    raw_pass = passes_5pct(ratios)
    norm_pass = passes_5pct(normalized)
    signal = reference_mean_b > 0
    return dict(primary_shells=total, primary_defined=raw_n, primary_undefined=total-raw_n,
                primary_all_defined=bool(total and raw_n == total), primary_normalized_defined=norm_n,
                primary_normalized_undefined=total-norm_n, reference_mean_B=reference_mean_b,
                zero_reference_mean_B=not signal, zero_model_mean_B=mean_b == 0,
                max_primary_fractional_power_error=float(raw_error.max()) if raw_n else None,
                max_primary_normalized_fractional_power_error=float(norm_error.max()) if norm_n else None,
                primary_power_pass_5pct=raw_pass if signal else None,
                primary_normalized_power_pass_5pct=norm_pass if signal else None,
                both_primary_power_pass_5pct=(raw_pass and norm_pass) if signal else None)


def _strict_primary_power(row: dict) -> bool | None:
    """Use maxima and coverage retained in both current and historical score receipts."""
    if row["zero_reference_mean_B"]:
        return None
    raw = row["max_primary_fractional_power_error"]
    normalized = row["max_primary_normalized_fractional_power_error"]
    return (row["primary_shells"] > 0
            and row["primary_defined"] == row["primary_normalized_defined"] == row["primary_shells"]
            and raw is not None and normalized is not None
            and 0 <= raw <= STRICT_POWER_TOL and 0 <= normalized <= STRICT_POWER_TOL)


def measure(fields, corrections, z, threads, box=256.):
    from .native_control import _digest_array

    s, c, x = (fields[k] for k in ("s", "c", "x"))
    t0 = perf_counter()
    truth, ledger = packed_reference.solve(s, c, box_len=box, redshift=z, threads=threads)
    seconds = perf_counter() - t0
    all_fields = dict(stock_ES=(x, {}, None), finite_PC=(truth, ledger, seconds), **corrections)
    results = {}
    # Timing the native rerun includes unchanged-stock verification and coeval setup.
    for name in METHODS:
        field, audit, wall = all_fields[name]
        metrics = statistics(field, c, s, truth)
        if name in ("stock_ES", "global_budget_ES", "continuous_budget_ES"):
            metrics["xhi_sha256"] = _digest_array(field)
        metrics["spectra"] = fft.spectra(field, c, box)
        results[name] = dict(**metrics, audit=audit, evaluation_seconds=wall)
    ref = results["finite_PC"]["spectra"]
    primary = np.asarray(ref["primary_shell"], dtype=bool)
    for r in results.values():
        r.update(primary_power(r["spectra"]["delta2_B"], ref["delta2_B"], primary, r["mean_B"],
                               results["finite_PC"]["mean_B"]))
    return results


def score_case(work, archives, seed, z, case, item, baseline, threads, model_path):
    from . import conservative, finite_learned, native_control

    archive, receipt, _ = item
    digest = receipt["archive_sha256"]
    if (baseline["native_sha256"] != digest or baseline["source_sha256"] != receipt["array_sha256"]["s"]
            or receipt["array_sha256"]["c"] != archives["original_flat"][1]["array_sha256"]["c"]
            or receipt["initial_density_sha256"] != archives["original_flat"][1]["initial_density_sha256"]):
        raise ValueError("Archived control grid or initial condition mismatch")
    identity = dict(commit=work.name, seed=seed, z=z, case=case, threads=threads,
                    archive_sha256=digest, arrays=receipt["array_sha256"], ic_sha256=receipt["initial_density_sha256"],
                    baseline_sha256=old._checksum(baseline), finite_model_sha256=MODEL_SHA256)
    dest = work / "scores" / f"seed{seed}" / f"z{z:g}" / f"{case}.json"
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            cached = read_sealed(dest)
            if cached["identity"] != identity:
                raise ValueError(f"Stale result at {dest}")
            return
        fields = old._load(archive, receipt)
        t0 = perf_counter()
        x, native_audit = native_control.evaluate(archive, receipt, z=z, seed=seed, work=work)
        native_seconds = perf_counter() - t0
        t0 = perf_counter()
        continuous, continuous_audit = native_control.continuous_on_archive(work, archive, receipt, threads)
        continuous_seconds = perf_counter() - t0
        t0 = perf_counter()
        y, periodic_audit = conservative.solve(fields["s"], fields["c"], box_len=256., threads=threads)
        periodic_seconds = perf_counter() - t0
        t0 = perf_counter()
        learned, learned_audit = finite_learned.solve_frozen(fields["s"], fields["c"], box_len=256., redshift=z,
                                                           threads=threads, model_path=model_path)
        learned_seconds = perf_counter() - t0
        results = measure(fields, {"global_budget_ES": (x, native_audit, native_seconds),
                                   "continuous_budget_ES": (continuous, continuous_audit, continuous_seconds),
                                   "periodic": (y, periodic_audit, periodic_seconds),
                                   "finite_learned": (learned, learned_audit, learned_seconds)}, z, threads)
        for name, prior_name in (("stock_ES", "ES"), ("finite_PC", "PC")):
            ref = baseline["spectra"][prior_name]
            got = results[name]["spectra"]
            fft._same_shells(ref, got)
            if (not np.isclose(got["xhi_volume"], ref["xhi_volume"], atol=1.e-13, rtol=1.e-9)
                    or not np.allclose(got["delta2_B"], ref["delta2_B"], rtol=1.e-8, atol=1.e-22)):
                raise ValueError(f"Failed to replay {name} spectra for {case}, seed={seed}, z={z:g}")
        row = dict(identity=identity, methods=results)
        write(dest, dict(**row, score_sha256=old._checksum(row)))
        print(f"{case} seed={seed} z={z:g} global_budget_ES MAE={results['global_budget_ES']['MAE_vs_finite']:.3g}, "
              f"periodic MAE={results['periodic']['MAE_vs_finite']:.3g}", flush=True)


def run(work, matched, prior, seed, shard, shards, threads):
    if seed not in SEEDS or not 0 <= shard < shards <= len(redshifts()) or not 1 <= threads <= 32:
        raise ValueError("Invalid worker partition or threads")
    records = {}
    for name in ("fid_flat", "fid_falling", "fid_rising"):
        folder = prior / "native" / name / f"seed{seed}"
        read_native_timing(folder, seed, **SCENARIOS[name])
        records[name] = (folder, json.loads((folder / "native_run.json").read_text()))
    for z in redshifts()[shard::shards]:
        baseline = read_sealed(matched / "scores" / f"seed{seed}" / f"z{z:g}.json")
        if (baseline["seed"], baseline["z"]) != (seed, z):
            raise ValueError("Baseline seed/redshift do not match")
        archives = old._inputs(records, matched, seed, z)
        for case in CASES:
            score_case(work, archives, seed, z, case, archives[case], baseline["cases"][case], threads, prior/"model.json")


def finite_budget_contrast(name, lower, higher):
    """Attribute a finite-transport neutral mass contrast to emitted and surviving photons."""
    out = dict(delta_emitted_per_H=None, delta_escaped_per_H=None, delta_unprocessed_per_H=None,
               predicted_neutral_mass_contrast_from_budget=None, signed_contrast_residual=None)
    counters = {"finite_PC": ("escaped_photons", "unresolved_photons"),
                "finite_learned": ("escaped", "unprocessed")}
    if name not in counters or "audit" not in lower or "audit" not in higher:
        return out
    escaped, pending = counters[name]
    def components(row):
        capacity = row["total_capacity"]
        return np.asarray([row["emitted_photons"], row["audit"][escaped], row["audit"][pending]]) / capacity
    emission, escape, unprocessed = (components(higher) - components(lower)).tolist()
    prediction = -emission + escape + unprocessed
    return dict(delta_emitted_per_H=emission, delta_escaped_per_H=escape, delta_unprocessed_per_H=unprocessed,
                predicted_neutral_mass_contrast_from_budget=prediction,
                signed_contrast_residual=higher["xHI_mass"]-lower["xHI_mass"]-prediction)


def slope_rows(scores):
    for (seed, z), cases in scores.items():
        for arm in ("original", "matched"):
            lo, hi = [cases[f"{arm}_{s}"] for s in ("falling", "rising")]
            for name in METHODS:
                dv = hi[name]["xHI_volume"] - lo[name]["xHI_volume"]
                dm = hi[name]["xHI_mass"] - lo[name]["xHI_mass"]
                dt = hi["finite_PC"]["xHI_volume"] - lo["finite_PC"]["xHI_volume"]
                reference_resolved = abs(dt) >= MIN_SLOPE_EFFECT
                candidate_resolved = abs(dv) >= MIN_SLOPE_EFFECT
                qualified = reference_resolved and candidate_resolved
                same_resolved_order = bool(candidate_resolved and dv*dt > 0) if reference_resolved else None
                yield dict(seed=seed, z=z, arm=arm, method=name, rising_minus_falling_volume=dv,
                           rising_minus_falling_mass=dm, finite_volume_delta=dt,
                           **finite_budget_contrast(name, lo[name], hi[name]),
                           finite_order_resolved=reference_resolved, candidate_order_resolved=candidate_resolved,
                           reproduces_resolved_reference_order=same_resolved_order,
                           slope_response_pass=(abs(dv-dt) <= SLOPE_RESPONSE_TOL and same_resolved_order is not False),
                           signed_volume_response_error=dv-dt, volume_order_resolved=qualified,
                           opposite_volume_order_if_resolved=bool(dv*dt < 0) if qualified else None)


def matched_rows(scores, seeds, epochs):
    for seed in seeds:
        for case in CASES:
            hist = {n: [(z, scores[seed, z][case][n]["spectra"]) for z in epochs] for n in METHODS}
            ref = hist["stock_ES"][0][1]
            for target in TARGETS:
                matches = {name: fft.match_history(h, target) for name, h in hist.items()}
                for i, k in enumerate(ref["k_cMpc_inv"]):
                    row = dict(seed=seed, case=case, target_xHI_volume=target, k_cMpc_inv=k,
                               modes=ref["modes"][i], primary_shell=ref["primary_shell"][i])
                    for name, v in matches.items():
                        for tag in ("status", "z_earlier", "z_later", "xhi_earlier", "xhi_later", "weight_later"):
                            row[f"{name}_{tag}"] = v[tag]
                        p = v["delta2_B"]
                        row[f"{name}_delta2_B"] = p[i] if p is not None else None
                        normalized = None
                        at_target = None
                        if p is not None:
                            mu0 = scores[seed, v["z_earlier"]][case][name]["mean_B"]
                            mu1 = scores[seed, v["z_later"]][case][name]["mean_B"]
                            w = v["weight_later"]
                            mean_at_target = (1-w)*mu0 + w*mu1
                            if mean_at_target > 0:
                                at_target = p[i] / mean_at_target / mean_at_target
                            if min(mu0, mu1) > 0:
                                a = v["delta2_B_earlier"][i] / mu0 / mu0
                                b = v["delta2_B_later"][i] / mu1 / mu1
                                normalized = (1-w)*a + w*b
                        row[f"{name}_normalized_delta2_B"] = normalized
                        row[f"{name}_target_normalized_delta2_B"] = at_target
                    for name in METHODS:
                        row[f"{name}_over_finite_PC"] = fft._ratio(row[f"{name}_delta2_B"], row["finite_PC_delta2_B"])
                        row[f"{name}_normalized_over_finite_PC"] = fft._ratio(row[f"{name}_normalized_delta2_B"],
                                                                              row["finite_PC_normalized_delta2_B"])
                        row[f"{name}_target_normalized_over_finite_PC"] = fft._ratio(
                            row[f"{name}_target_normalized_delta2_B"], row["finite_PC_target_normalized_delta2_B"])
                    yield row


def fixed_rows(scores):
    for (seed, z), cases in scores.items():
        for case, methods in cases.items():
            ref = methods["finite_PC"]["spectra"]
            for i, k in enumerate(ref["k_cMpc_inv"]):
                row = dict(seed=seed, z=z, case=case, k_cMpc_inv=k, modes=ref["modes"][i],
                           primary_shell=ref["primary_shell"][i])
                for name in METHODS:
                    p = methods[name]["spectra"]["delta2_B"][i]
                    mu = methods[name]["mean_B"]
                    row[f"{name}_delta2_B"] = p
                    row[f"{name}_mean_B"] = mu
                    row[f"{name}_normalized_delta2_B"] = (p/mu)/mu if mu > 0 else None
                yield row


def accounting(audit, method, metrics):
    reservoir, reported = None, None
    if method == "finite_PC":
        reservoir = audit["escaped_photons"] + audit["unresolved_photons"]
        reported = audit["relative_photon_residual"]
    elif method in ("global_budget_ES", "continuous_budget_ES"):
        reservoir, reported = audit["pc_remaining_photons"], audit["relative_ledger"]
    elif method == "periodic":
        reservoir, reported = audit["reservoir"], audit["relative_photon_residual"]
    elif method == "finite_learned":
        reservoir, reported = audit["escaped"]+audit["unprocessed"], audit["relative_ledger"]
    emitted, used = metrics["emitted_photons"], metrics["inferred_ionized_atoms"]
    balance = None if reservoir is None else emitted-used-reservoir
    residual = balance/emitted if balance is not None and emitted > 0 else None
    passed = None if balance is None else (abs(balance) <= LEDGER_TOL*emitted and abs(reported) <= LEDGER_TOL)
    return dict(accounted_reservoir_photons=reservoir, reported_relative_ledger=reported,
                reconstructed_signed_ledger_photons=balance, reconstructed_signed_relative_ledger=residual,
                ledger_within_tolerance=passed)


def save_table(path, rows):
    it = iter(rows)
    first = next(it)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(it)


def _native_field_verified(metrics, kind, identity, binary_sha):
    from .native_control import STOCK_FIELD_ATOL

    audit = metrics["audit"]
    mode = audit.get("evidence_mode")
    diff = audit.get("max_abs_stock_xhi_difference")
    stock_ok = (mode == "exact_regeneration" and audit.get("stock_xhi_sha256") == identity["arrays"]["x"]
                or mode == "archived_source_density" and bool(audit.get("stock_xhi_sha256"))
                and diff is not None and 0 <= diff <= STOCK_FIELD_ATOL)
    return (stock_ok and audit.get("photon_cons_type") == kind
            and audit.get("native_binary_sha256") == binary_sha
            and audit.get("archive_sha256") == identity["archive_sha256"]
            and bool(audit.get("xhi_sha256")) and audit["xhi_sha256"] == metrics.get("xhi_sha256"))


def report(work, seeds=SEEDS, epochs=None):
    from .continuity_check import _campaign_build, _check_pair, _criteria

    epochs = redshifts() if epochs is None else epochs
    scores, results = {}, []
    verified_input_cases = 0
    verified_native_cases = 0
    verified_continuous_cases = 0
    binary_sha = None
    if (work / "build" / "native_build" / "build_manifest.json").is_file():
        library, _ = _campaign_build(work)
        binary_sha = old.stock.digest(library)
    for seed in seeds:
        for z in epochs:
            cases = {}
            for case in CASES:
                path = work / "scores" / f"seed{seed}" / f"z{z:g}" / f"{case}.json"
                data = read_sealed(path)
                who = data["identity"]
                if (who["commit"], who["seed"], who["z"], who["case"]) != (work.name, seed, z, case):
                    raise ValueError(f"Unexpected score identity at {path}")
                methods = data["methods"]
                arrays = who.get("arrays", {})
                earlier = methods["global_budget_ES"]["audit"]
                input_verified = (all(who.get(k) for k in ("archive_sha256", "ic_sha256", "baseline_sha256"))
                    and all(arrays.get(k) for k in ("s", "c", "x"))
                    and (earlier.get("seed"), earlier.get("z")) == (seed, z)
                    and who["archive_sha256"] == earlier.get("archive_sha256")
                    and who["ic_sha256"] == earlier.get("initial_density_sha256")
                    and arrays["s"] == earlier.get("source_sha256") and arrays["c"] == earlier.get("capacity_sha256")
                    and arrays["x"] == earlier.get("archived_stock_xhi_sha256") == methods["stock_ES"].get("xhi_sha256"))
                if (input_verified and who.get("finite_model_sha256")
                        == methods["finite_learned"]["audit"].get("model_sha256") == MODEL_SHA256):
                    verified_input_cases += 1
                if input_verified and binary_sha:
                    verified_native_cases += _native_field_verified(methods["global_budget_ES"], "global-budget", who, binary_sha)
                    verified_continuous_cases += _native_field_verified(methods["continuous_budget_ES"], "continuous-budget", who, binary_sha)
                for name in METHODS:
                    entry = dict(seed=seed, z=z, case=case, method=name)
                    entry.update({k: v for k, v in methods[name].items() if k not in ("audit", "spectra")})
                    entry["both_primary_power_pass_1pct"] = _strict_primary_power(entry)
                    finite = methods["finite_PC"]["audit"]
                    entry.update(accounting(methods[name]["audit"], name, entry))
                    emitted = entry["emitted_photons"]
                    entry["source_utilization_error_vs_finite"] = ((entry["inferred_ionized_atoms"]
                        - methods["finite_PC"]["inferred_ionized_atoms"])/emitted if emitted else None)
                    entry.update(finite_escaped_photons=finite["escaped_photons"], finite_unresolved_photons=finite["unresolved_photons"],
                                 finite_ledger=finite["relative_photon_residual"],
                                 learned_escaped_photons=methods[name]["audit"].get("escaped"),
                                 learned_unprocessed_photons=methods[name]["audit"].get("unprocessed"),
                                 native_replay_mode=methods[name]["audit"].get("evidence_mode"),
                                 max_abs_replayed_stock_difference=methods[name]["audit"].get("max_abs_stock_xhi_difference"),
                                 final_mixing_fraction=methods[name]["audit"].get("final_mixing_fraction"))
                    results.append(entry)
                cases[case] = methods
            scores[seed,z] = cases
    slopes = list(slope_rows(scores))
    stats = {}
    for name in METHODS:
        group = [r for r in results if r["method"] == name]
        pairs = [r for r in slopes if r["method"] == name]
        ranked = [r for r in slopes if r["method"] == name and r["volume_order_resolved"]]
        referred = [r for r in slopes if r["method"] == name and r["finite_order_resolved"]]
        photon_errors = [abs(r["signed_inventory_error_per_emitted"]) for r in group if r["signed_inventory_error_per_emitted"] is not None]
        signal = [r for r in group if not r["zero_reference_mean_B"]]
        ledger = [r for r in group if r["ledger_within_tolerance"] is not None]
        stats[name] = dict(coevals=len(group), max_mass_error_vs_closed=max(abs(r["signed_mass_error_vs_closed"]) for r in group),
                           max_abs_inventory_error_per_emitted=max(photon_errors, default=None),
                           max_abs_source_utilization_error=max(photon_errors, default=None),
                           max_abs_source_utilization_error_vs_finite=max((abs(r["source_utilization_error_vs_finite"])
                               for r in group if r["source_utilization_error_vs_finite"] is not None), default=None),
                           source_utilization_defined_coevals=len(photon_errors),
                           max_reported_relative_ledger=max((abs(r["reported_relative_ledger"]) for r in ledger),default=None),
                           max_abs_reconstructed_relative_ledger=max((abs(r["reconstructed_signed_relative_ledger"]) for r in ledger
                               if r["reconstructed_signed_relative_ledger"] is not None),default=None),
                           ledger_applicable=len(ledger), ledger_passes=sum(r["ledger_within_tolerance"] for r in ledger),
                           closed_mass_passes=sum(r["closed_mass_within_tolerance"] for r in group),
                           mean_MAE_vs_finite=mean(r["MAE_vs_finite"] for r in group),
                           finite_core_passes=sum(r["core_precision_recall_pass"] for r in group),
                           finite_power_passes=sum(r["primary_power_pass_5pct"] is True for r in group),
                           finite_power_applicable=len(signal),
                           finite_normalized_power_passes=sum(r["primary_normalized_power_pass_5pct"] for r in signal),
                           finite_both_power_passes=sum(r["both_primary_power_pass_5pct"] for r in signal),
                           finite_both_power_passes_1pct=sum(r["both_primary_power_pass_1pct"] for r in signal),
                           zero_finite_mean_B_coevals=len(group)-len(signal),
                           zero_model_mean_B_on_finite_signal=sum(r["zero_model_mean_B"] for r in signal),
                           finite_signal_primary_shells=sum(r["primary_shells"] for r in signal),
                           finite_signal_raw_undefined_shells=sum(r["primary_undefined"] for r in signal),
                           finite_signal_normalized_undefined_shells=sum(r["primary_normalized_undefined"] for r in signal),
                           worst_defined_raw_power_error=max((r["max_primary_fractional_power_error"] for r in signal
                               if r["max_primary_fractional_power_error"] is not None),default=None),
                           worst_defined_normalized_power_error=max((r["max_primary_normalized_fractional_power_error"]
                               for r in signal if r["max_primary_normalized_fractional_power_error"] is not None),default=None),
                           finite_false_saturations=sum(r["false_saturation"] for r in group),
                           finite_missed_saturations=sum(r["missed_saturation"] for r in group),
                           meaningful_opposite_volume_order=sum(r["opposite_volume_order_if_resolved"] for r in ranked),
                           meaningful_order_tests=len(ranked), finite_resolved_order_tests=len(referred),
                           reference_order_failures=sum(not r["reproduces_resolved_reference_order"] for r in referred),
                           paired_slope_tests=len(pairs), slope_response_failures=sum(not r["slope_response_pass"] for r in pairs),
                           underresolved_responses=sum(not r["candidate_order_resolved"] for r in referred),
                           max_abs_volume_response_error=max(abs(r["signed_volume_response_error"]) for r in slopes if r["method"]==name))
    summary = dict(complete=True, commit=work.name, seeds=list(seeds), redshifts=list(epochs),
                   coevals_per_method=len(seeds)*len(epochs)*len(CASES), min_resolved_slope_effect=MIN_SLOPE_EFFECT,
                   absolute_slope_response_tolerance=SLOPE_RESPONSE_TOL, strict_primary_power_tolerance=STRICT_POWER_TOL,
                   closed_mass_tolerance=MASS_TOL, relative_ledger_tolerance=LEDGER_TOL, methods=stats,
                   normalized_power="Delta2_B / volume_mean(xHI * capacity)^2; each coeval uses its own mean",
                   matched_normalized_power="linear interpolation of the two normalized endpoint powers in volume xHI",
                   power_applicability="finite mean B > 0; every primary shell must be defined in both spectra",
                   source_utilization_error="(delivered ions - min(emitted,capacity)) / emitted; defined for emitted > 0",
                   frozen_finite_model_sha256=MODEL_SHA256)
    native = [r for r in results if r["method"] == "global_budget_ES"]
    summary["native_regeneration"] = {
        "exact": sum(r["native_replay_mode"] == "exact_regeneration" for r in native),
        "from_archived_grids": sum(r["native_replay_mode"] == "archived_source_density" for r in native),
        "maximum_stock_field_difference": max((r["max_abs_replayed_stock_difference"] for r in native
                                               if r["max_abs_replayed_stock_difference"] is not None), default=None),
    }
    summary["z7_5_response"] = []
    if 7.5 in epochs:
        for arm in ("original", "matched"):
            for name in METHODS:
                subset = [r for r in slopes if r["z"]==7.5 and r["arm"]==arm and r["method"]==name]
                summary["z7_5_response"].append(dict(arm=arm, method=name, seeds=len(subset),
                    mean_rising_minus_falling_volume=mean(r["rising_minus_falling_volume"] for r in subset),
                    mean_rising_minus_falling_mass=mean(r["rising_minus_falling_mass"] for r in subset),
                    opposite_if_resolved=sum(r["opposite_volume_order_if_resolved"] is True for r in subset),
                    unresolved_reference=sum(not r["finite_order_resolved"] for r in subset)))
    if SEEDS[0] in seeds:
        summary["historical_endpoint"] = endpoint_summary(work)
        rel = Path("thresholds")/f"seed{SEEDS[0]}"/"threshold_scan.json"
        scan = json.loads((work/rel).read_text())
        if scan["settings"]["seed"] != SEEDS[0] or set(scan["slopes"]) != {"falling", "rising"}:
            raise ValueError("Incorrect native yield perturbation controls")
        summary["threshold_scan"] = dict(path=str(rel), settings=scan["settings"], slopes={})
        for slope, v in scan["slopes"].items():
            cell = v["cell_threshold"]
            summary["threshold_scan"]["slopes"][slope] = dict(status=cell["status"], selected_cell=cell.get("selected_cell"),
                response=cell.get("response"), input_delta_factor_retained=cell.get("input_delta_factor_retained"))
    for name in CANDIDATES:
        m = stats[name]
        m["intended_photon_boundary"] = "finite_reach" if name == "finite_learned" else "closed_box"
        m["closed_accounting_passed"] = m["closed_mass_passes"] == m["ledger_passes"] == m["coevals"]
        m["retains_finite_reference_metrics"] = (m["finite_core_passes"] == m["coevals"]
            and m["finite_both_power_passes"] == m["finite_power_applicable"]
            and m["finite_false_saturations"] == m["finite_missed_saturations"] == 0)
        m["reproduces_finite_slope_response"] = m["finite_resolved_order_tests"] > 0 and m["slope_response_failures"] == 0
        m["ledger_and_finite_reference_passed"] = (m["ledger_passes"] == m["coevals"] and m["retains_finite_reference_metrics"]
            and 0 < m["finite_power_applicable"] == m["finite_both_power_passes_1pct"]
            and m["reproduces_finite_slope_response"])
    # "complete" marks a readable report, including partial studies and failed scientific tests.
    scans = {}
    for seed in seeds:
        if seed not in SEEDS or 7.5 not in epochs:
            continue
        scan = json.loads((work / "continuity" / f"seed{seed}.json").read_text())
        cases = scan["cases"]
        if (scan["campaign_commit"] != work.name or len(cases) != 2
                or [r["alpha_esc"] for r in cases] != [-.5, .5]
                or any(r["seed"] != seed or r["z"] != 7.5 for r in cases)):
            raise ValueError("Continuous ES crossing receipt has the wrong identity")
        target_archive = scores[seed, 7.5]["original_flat"]["global_budget_ES"]["audit"]["archive_sha256"]
        crossings_pass = []
        for case, key in zip(cases, ("matched_falling", "matched_rising")):
            native_audit = scores[seed, 7.5][key]["continuous_budget_ES"]["audit"]
            global_audit = scores[seed, 7.5][key]["global_budget_ES"]["audit"]
            if (case["archive_sha256"] != native_audit["archive_sha256"]
                    or case["source_sha256"] != global_audit["source_sha256"]
                    or case["capacity_sha256"] != global_audit["capacity_sha256"]
                    or case["hires_density_sha256"] != global_audit["initial_density_sha256"]
                    or case["matched_target_archive_sha256"] != target_archive
                    or scan["native_template_sha256"] != old.stock.TEMPLATE_SHA
                    or scan["native_library_sha256"] != native_audit["native_binary_sha256"]):
                raise ValueError("Threshold and coeval comparisons used different native inputs or builds")
            levels = case["nested_intervals"]
            coarse, fine = (levels[str(n)]["methods"]["continuous_budget_ES"]
                            for n in (scan["depth"] - 4, scan["depth"]))
            tests = _criteria(coarse, fine)
            crossings_pass.append(tests == case["finest_tests"]["continuous_budget_ES"] and all(tests.values()))
        scans[seed] = bool(scan["all_passed"] and scan["matched_pair_passed"] and _check_pair(cases)
                           and all(crossings_pass) and all(r["continuous_budget_passed"] for r in cases))
    summary["continuous_ES_validation"] = dict(
        seed_crossings=scans, closed_mass_and_ledger=stats["continuous_budget_ES"]["closed_accounting_passed"],
        verified_native_cases=verified_continuous_cases,
        passed=(set(scans) == set(SEEDS) and all(scans.values())
                and sorted(seeds) == sorted(SEEDS) and verified_continuous_cases == len(native)
                and stats["continuous_budget_ES"]["closed_accounting_passed"]
                and sorted(epochs) == sorted(redshifts())))
    production_checks = dict(
        full_seed_and_redshift_matrix=(sorted(seeds) == sorted(SEEDS) and sorted(epochs) == sorted(redshifts())),
        verified_archives_and_production_weights=(verified_input_cases == len(native)),
        verified_native_replays=(verified_native_cases == len(native)),
        finite_reference_ledger=(stats["finite_PC"]["ledger_passes"] == len(native)),
        historical_endpoint=(summary.get("historical_endpoint", {}).get("endpoint_repair_verified") is True),
        finite_learned_field_power_ledger_and_slope=stats["finite_learned"]["ledger_and_finite_reference_passed"])
    summary["production_finite_validation"] = dict(passed=all(production_checks.values()), checks=production_checks)
    out = work / "reports"
    out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        save_table(stage / "per_epoch.csv", results)
        save_table(stage / "slope_order.csv", slopes)
        save_table(stage / "matched_power.csv", matched_rows(scores, seeds, epochs))
        save_table(stage / "coeval_power.csv", fixed_rows(scores))
        for f in stage.iterdir():
            os.replace(f, out / f.name)
        write(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--report", action="store_true")
    modes.add_argument("--replay-endpoint", type=Path, metavar="ARCHIVED_Z6_NPZ")
    parser.add_argument("--matched", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--threads", type=int, default=32)
    a = parser.parse_args()
    if a.report:
        print(json.dumps(report(a.work), indent=2))
    elif a.replay_endpoint:
        if a.prior is None:
            parser.error("--replay-endpoint requires --prior")
        replay_endpoint(a.work, a.replay_endpoint, a.prior/"model.json", a.threads)
    else:
        if a.prior is None or a.matched is None or a.seed is None:
            parser.error("Run requires --prior, --matched, --seed")
        run(a.work, a.matched, a.prior, a.seed, a.shard, a.shards, a.threads)


if __name__ == "__main__":
    main()
