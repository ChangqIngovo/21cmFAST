"""Reproduce the L256 N32 developmental control with two archived native realizations.

Run as a module from the checkout in the prepared physics environment. The
series directory on PYTHONPATH supplies highres_transfer from the frozen L256
release. --controls contains seed{2821,2822}_z{6,6.5} from the OpenMP bundle.
Only the two endpoint redshifts per seed use coeval native inputs. Interior
cases interpolate the native inputs and recompute the finite teacher and v2.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from research.pc_analytic.solver import solve
from research.pc_analytic_emulator import late_candidate as ref
from research.pc_analytic_emulator.sweep_models import inference
from research.pc_analytic_emulator.late_campaign.verify_runtime.score import diagnostics
from . import model
from .score import BAND, audit_spectra

TRAIN, EVALUATE = 2821, 2822
BOX = 256.
EPOCHS = (6.5, 6.45, 6.425, 6.4, 6.375, 6.35, 6.3, 6.25, 6.)


def native(controls, seed, z):
    directory = controls / f"seed{seed}_z{z:g}"
    meta = ref.read(directory / "native.json")
    receipt = ref.read(directory / "teacher_receipt.json")
    if meta["identity"]["inputs"]["random_seed"] != seed or meta["identity"]["redshift"] != z:
        raise ValueError(f"Unpaired native control in {directory}")
    with np.load(directory / "source.npz", allow_pickle=False) as data:
        arrays = {k: data[k] for k in ("source", "capacity", "native_es_xhi")}
    if any(hashlib.sha256(np.ascontiguousarray(a)).hexdigest() != meta["array_sha256"][k]
           for k, a in arrays.items()):
        raise ValueError(f"Native array changed in {directory}")
    with np.load(directory / "teacher.npz", allow_pickle=False) as data:
        target = data["teacher_xHI"]
    return meta["initial_conditions_sha256"], arrays, receipt, target


def paired_cases(controls, seed, release, threads):
    from highres_transfer import predict_transfer

    early_ic, early, receipt, early_truth = native(controls, seed, 6.5)
    late_ic, late, _, late_truth = native(controls, seed, 6.)
    if early_ic != late_ic or early["capacity"].shape != (32, 32, 32):
        raise ValueError("Expected a single N32 realization")
    cfg = receipt["identity"]["campaign"]["configuration"]
    if cfg["box_len"] != BOX:
        raise ValueError("Expected a 256 cMpc box")
    hydrogen = receipt["record"]["input"]["nH_mean_comoving_cm3"]
    paired = {}
    ledgers = []
    for z in EPOCHS:
        weight = (6.5 - z) / .5
        s, c, es = [(1. - weight) * early[k] + weight * late[k]
                    for k in ("source", "capacity", "native_es_xhi")]
        inp = dict(source=s, capacity=c, native_es_xHI=es)
        base, _ = predict_transfer(release, s, c, es, z, BOX)
        ref_out = solve(s, c, box_len=BOX, redshift=z, nH_mean_comoving_cm3=hydrogen,
                        sigma_cm2=cfg["sigma_cm2"], threads=threads, **cfg["analytic"])
        audit = ref_out["audit"]
        if not (audit["complete"] and audit["ledger_passed"]):
            raise ValueError(f"Finite teacher failed at seed={seed} z={z:g}")
        ledgers.append(abs(audit["relative_photon_residual"]))
        truth = 1. - ref_out["ionized"] / c
        if z in (6.5, 6.):
            expected = early_truth if z == 6.5 else late_truth
            np.testing.assert_allclose(truth, expected, atol=2.e-15, rtol=0.)
        paired[z] = (inp, {k: base[k] for k in (*ref.FIELD_ARRAYS, *ref.SCALARS)}, truth)
        print(f"Paired N32 seed={seed} z={z:g}", flush=True)
    return early_ic, paired, max(ledgers)


def original_wavelet(training, *, training_seed=TRAIN):
    inp, base, truth = training[6.5]
    spatial = [(inp["source"], inp["capacity"], inp["native_es_xHI"], base["xHI"], truth, 6.5, BOX)]
    params = inference.registry()["wavelet_mlp"].fit(iter(spatial), "wavelet_mlp")
    heads = ref.fit_heads(((*training[z], training_seed, z) for z in (6.5, 6.25, 6.)), BOX)
    heads["first_shell_gains"] = [0.] * len(heads["first_shell_gains"])
    return dict(incumbent=dict(schema=ref.SCHEMA, dimension=32, box_len=BOX, **heads),
                components=[dict(name="wavelet_mlp", parameters=params)],
                alternative_inventory=inference.fit_inventory(spatial))


def with_anchor(seed, cases, wave):
    for z in EPOCHS:
        inp, base, truth = cases[z]
        anchor = inference.predict(wave, inp, base, redshift=z, box_len=BOX)
        yield seed, z, inp, base, anchor, truth


def run(controls, release, threads, path):
    if path.exists():
        raise FileExistsError(path)
    if threads < 1:
        raise ValueError("A positive teacher thread count is required")
    train_ic, training, train_ledger = paired_cases(controls, TRAIN, release, threads)
    wave = original_wavelet(training)
    weights = model.fit(with_anchor(TRAIN, training, wave), box_len=BOX)
    test_ic, evaluated, test_ledger = paired_cases(controls, EVALUATE, release, threads)
    if train_ic == test_ic:
        raise ValueError("Evaluation repeats the training initial conditions")
    rows = []
    for seed, z, inp, base, anchor, truth in with_anchor(EVALUATE, evaluated, wave):
        fields = {"frozen_v2": base, "wavelet_mlp": anchor}
        for kind in ("anchor_rank", "ordinal"):
            fields[kind] = model.predict(weights, inp, base, anchor, z, BOX, variant=kind)
        for kind, pred in fields.items():
            m = diagnostics(inp, truth, pred, BOX)
            audit_spectra(m)
            if not m["checks"]["photon_ledger"]:
                raise ValueError(f"{kind} failed its ledger at z={z:g}")
            band = m["bands"][BAND]
            rows.append(dict(seed=seed, z=z, input=("coeval" if z in (6.5, 6.) else "interpolated_native"),
                             method=kind, MAE=m["MAE"], teacher_mass=m["teacher_xHI_mass"],
                             predicted_mass=m["prediction_xHI_mass"], cores=m["cores_gt_0p9"],
                             low_k_max_error=band["max_abs_error"],
                             normalized_low_k_max_error=band["mass_normalized_max_abs_error"],
                             low_k_complex_rms=m["low_k_residual_rms"],
                             relative_photon_residual=m["relative_photon_residual"]))
    report = dict(dimension=32, box_cMpc=BOX, role="developmental check", epochs=list(EPOCHS),
                  training_seed=TRAIN, evaluation_seed=EVALUATE, training_ic=train_ic, evaluation_ic=test_ic,
                  native_endpoints=[6.5, 6.], wavelet_spatial_training_redshifts=[6.5],
                  one_seed_budget_cross_validation=False,
                  max_finite_teacher_ledger=max(train_ledger, test_ledger), rows=rows)
    ref.write_json(path, report, immutable=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--v2-release", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.controls, args.v2_release, args.threads, args.output)
