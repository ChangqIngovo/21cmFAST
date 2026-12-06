"""Benchmark coeval fields on the fourteen archived portable L256/N32 controls.

Run with --native under a Python environment containing the global-budget
21cmFAST build to regenerate its field alongside the archived uncorrected field.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np

from research.pc_field_emulator.evaluation import shell_spectra
from .conservative import solve

SEEDS = (2821, 2822)
EPOCHS = (10., 9., 8., 7.5, 7., 6.5, 6.)
CORE = .9


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verified(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Different archived inputs at {path}")
    return expected


def native_pair(inputs, receipt, z, fields):
    """Standard driver: replay same native inputs, density, source and stock xHI."""
    from py21cmfast.input_serialization import deserialize_inputs
    from py21cmfast.wrapper.inputs import InputParameters
    from research.pc_transfer_emulator.native_replay.replay import fingerprint
    from .native_control import _regenerate

    pars = deserialize_inputs({k: v for k, v in inputs.items() if k not in {"node_redshifts", "random_seed"}},
                              safe=True)
    conf = InputParameters(**pars, random_seed=inputs["random_seed"], node_redshifts=inputs["node_redshifts"])
    identity = dict(initial_density_sha256=receipt["initial_conditions_sha256"], array_sha256=fingerprint(fields))
    with TemporaryDirectory() as directory:
        stock, _ = _regenerate(conf, z, identity, Path(directory), False)
    with TemporaryDirectory() as directory:
        candidate, ledger = _regenerate(conf, z, identity, Path(directory), True)
    return stock, candidate, ledger


def field_metrics(field, truth, capacity, ratio, primary):
    if field.shape != truth.shape or not np.isfinite(field).all() or np.any((field < 0) | (field > 1)):
        raise ValueError("Invalid model xHI")
    a, b = truth > CORE, field > CORE
    tp = int(np.count_nonzero(a & b))
    fp, fn = int(np.count_nonzero(b)) - tp, int(np.count_nonzero(a)) - tp
    fractional = [abs(value - 1) for value, keep in zip(ratio, primary) if keep and value is not None]
    passes = bool(fractional) and len(fractional) == sum(primary) and max(fractional) <= .05
    return dict(MAE=float(np.mean(np.abs(truth-field))), xHI_volume=float(np.mean(field)),
                xHI_mass=float(np.sum(capacity * field) / np.sum(capacity)),
                core_tp=tp, core_fp=fp, core_fn=fn, core_recall=tp/(tp+fn) if tp+fn else None,
                core_precision=tp/(tp+fp) if tp+fp else None, core_iou=tp/(tp+fp+fn) if tp+fp+fn else None,
                false_saturation=bool(np.any(truth) and not np.any(field)),
                missed_saturation=bool(np.any(field) and not np.any(truth)),
                defined_primary_shells=len(fractional), worst_primary_fractional_power_error=max(fractional, default=None),
                all_primary_within_5pct=passes if np.any(truth) else None)


def summarize(rows, method):
    group = [r["models"][method] for r in rows]
    recall = [a["core_recall"] for a in group if a["core_recall"] is not None]
    iou = [a["core_iou"] for a in group if a["core_iou"] is not None]
    applicable = [a["all_primary_within_5pct"] for a in group if a["all_primary_within_5pct"] is not None]
    errors = [a["worst_primary_fractional_power_error"] for a in group
              if a["worst_primary_fractional_power_error"] is not None]
    return dict(mean_MAE=mean(a["MAE"] for a in group), max_MAE=max(a["MAE"] for a in group),
                min_defined_core_recall=min(recall, default=None), min_defined_core_iou=min(iou, default=None),
                false_saturations=sum(a["false_saturation"] for a in group),
                missed_saturations=sum(a["missed_saturation"] for a in group),
                worst_primary_fractional_power_error=max(errors, default=None),
                primary_power_pass_5pct=sum(applicable), primary_power_tests=len(applicable))


def run(root, threads=1, native=None):
    rows = []
    for seed in SEEDS:
        for z in EPOCHS:
            folder = root / f"seed{seed}_z{z:g}"
            nrec = json.loads((folder / "native_receipt.json").read_text())
            trec = json.loads((folder / "teacher_receipt.json").read_text())
            if any((r["record"]["seed"], r["record"]["redshift"]) != (seed, z) for r in (nrec, trec)):
                raise ValueError(f"Mismatched seed or redshift at {folder}")
            source_sha = verified(folder / "source.npz", nrec["files"]["source.npz"])
            truth_sha = verified(folder / "teacher.npz", trec["files"]["fields.npz"])
            verified(folder / "native.json", nrec["files"]["native.json"])
            metadata = json.loads((folder / "native.json").read_text())
            inputs = metadata["identity"]["inputs"]
            if (inputs["simulation_options"]["BOX_LEN"], inputs["simulation_options"]["HII_DIM"],
                    inputs["astro_params"]["ALPHA_ESC"]) != (256., 32, 0.):
                raise ValueError(f"Unexpected physical inputs at {folder}")
            with np.load(folder / "source.npz", allow_pickle=False) as src, np.load(folder / "teacher.npz", allow_pickle=False) as ref:
                s, c, stock = src["source"], src["capacity"], src["native_es_xhi"]
                if not all(np.array_equal(ref[k], val) for k, val in (("source", s), ("capacity", c), ("native_es_xHI", stock))):
                    raise ValueError(f"Native and finite transport used different input cubes at {folder}")
                truth = ref["teacher_xHI"]
            periodic, audit = solve(s, c, threads=threads)
            fields = dict(stock_ES=stock, finite_PC=truth, periodic=periodic)
            row = dict(seed=seed, z=z, source_npz_sha256=source_sha, finite_teacher_npz_sha256=truth_sha,
                       initial_conditions_sha256=metadata["initial_conditions_sha256"],
                       finite_relative_ledger=trec["record"]["photon_ledger"]["relative_photon_residual"],
                       periodic_relative_ledger=audit["relative_photon_residual"],
                       periodic_final_mixing_fraction=audit["final_mixing_fraction"])
            if native is not None:
                replay, corrected, native_ledger = native(inputs, metadata, z, {"x": stock, "s": s, "c": c})
                if not np.array_equal(replay, stock):
                    raise ValueError(f"Uncorrected native replay does not reproduce archived stock at {folder}")
                fields["global_budget_ES"] = corrected
                row["native_retained_photons"] = native_ledger["pc_remaining_photons"]
                emitted = np.sum(s, dtype=np.longdouble)
                corrected_ions = np.sum(c * (1. - corrected.astype(np.float64)), dtype=np.longdouble)
                row["native_relative_ledger"] = float(abs(emitted - corrected_ions - row["native_retained_photons"])
                                                       / (emitted or 1.))
                row["native_signed_unused_below_closed_target_per_emitted"] = float(
                    (min(emitted, np.sum(c, dtype=np.longdouble)) - corrected_ions) / (emitted or 1.))
                if row["native_relative_ledger"] > 1.e-9:
                    raise ValueError(f"Native reservoir and delivered ionized mass do not close at {folder}")
            spectra = shell_spectra(dict(teacher=c*truth, **{name: c*x for name,x in fields.items()}), 256.)
            delta_k = spectra["shell_width_cMpc_inv"]
            cutoff = spectra["k_max_cMpc_inv"] / 2
            primary = [(np.floor(k/delta_k+.5)+.5)*delta_k <= cutoff for k in spectra["k_cMpc_inv"]]
            row["models"] = {name: field_metrics(x, truth, c, spectra[f"ratio_{name}"], primary)
                             for name, x in fields.items()}
            rows.append(row)
    return dict(geometry=dict(L_cMpc=256., ionization_grid=32, initial_grid=96, seeds=list(SEEDS),
                              redshifts=list(EPOCHS), alpha_esc=0.),
                comparison="Fixed redshift. Archived source_periodic_cube finite-opacity teacher. "
                           "Periodic model uses closed, complete-mixing boundary. Spectra use real-space xHI*(1+delta), "
                           "whole shells with upper edge <= kNy/2. Zero/undetectable reference power has undefined ratios.",
                measurements="Archived control sources have a single alpha_esc. They test field morphology, "
                             "spectrum and budget. A redshift sequence also changes density and spatial source "
                             "pattern and cannot settle fixed-field continuity or slope signs.",
                summary={name: summarize(rows,name) for name in fields}, rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--controls", type=Path, required=True, help="Directory of portable seed*_z* control archives")
    cli.add_argument("--native", action="store_true", help="Also regenerate stock and global-budget with the native backend")
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    report = run(args.controls, args.threads, native_pair if args.native else None)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
