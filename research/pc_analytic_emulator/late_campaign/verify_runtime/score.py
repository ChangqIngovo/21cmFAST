"""Replay frozen neutral-field models and measure late neutral cores and saturation."""
import argparse
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def mask_counts(truth, prediction, *, core):
    if core:
        t, p = truth > .9, prediction > .9
    else:
        t, p = truth >= .5, prediction >= .5
    total_t, total_p = int(t.sum()), int(p.sum())
    tp = int(np.count_nonzero(t & p))
    union = total_t + total_p - tp
    return dict(teacher=total_t, predicted=total_p, tp=tp, fp=total_p-tp, fn=total_t-tp,
                precision=tp/total_p if total_p else None, recall=tp/total_t if total_t else None,
                iou=tp/union if union else None)


def diagnostics(inputs, truth, pred, box):
    from research.pc_analytic_emulator.sweep_models.search import metrics

    result = metrics(inputs, truth, pred, box)
    result["cores_gt_0p9"] = mask_counts(truth, pred["xHI"], core=True)
    result["islands_ge_0p5"] = mask_counts(truth, pred["xHI"], core=False)
    result["teacher_nonzero_cells"] = int(np.count_nonzero(truth))
    result["prediction_nonzero_cells"] = int(np.count_nonzero(pred["xHI"]))
    result["max_predicted_xHI"] = float(np.max(pred["xHI"]))
    return result


def focus_checks(cases, name, seed):
    at = {r["z"]: r["methods"] for r in cases}
    partial, base = at[6.5][name], at[6.5]["frozen_v2"]
    last = at[6.0][name]
    band = partial["bands"]["previous_physical_band"]
    core = partial["cores_gt_0p9"]
    old = base["cores_gt_0p9"]
    result = dict(
        field_MAE_improved=partial["MAE"] < base["MAE"],
        mask_disagreement_no_worse=partial["phase_disagreement"] <= base["phase_disagreement"],
        complex_low_k_RMS_improved=partial["low_k_residual_rms"] < base["low_k_residual_rms"],
        all_eight_shells_within_one_percent=(band["defined"] == 8 and band["undefined"] == 0
                                              and band["above_one_percent"] == 0),
        core_IoU_improved=(core["iou"] > old["iou"] if core["teacher"] and old["iou"] is not None else None),
        z6_endpoint_matches=(last["teacher_saturated"] == (last["prediction_nonzero_cells"] == 0)),
        photon_ledger_all_epochs=all(r["methods"][name]["checks"]["photon_ledger"] for r in cases),
    )
    if seed == 95417:
        result["archived_z6_teacher_fully_ionized"] = last["teacher_nonzero_cells"] == 0
    return result


def save_arrays(path, field):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(f, xHI=field["xHI"], xHII=field["xHII"],
                                predicted_unabsorbed_photons=field["predicted_unabsorbed_photons"])
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_csv(path, cases):
    rows = []
    for case in cases:
        for name, m in case["methods"].items():
            core = m["cores_gt_0p9"]
            band = m["bands"]["previous_physical_band"]
            rows.append(dict(seed=case["seed"], z=case["z"], model=name, teacher_mass=m["teacher_xHI_mass"],
                             predicted_mass=m["prediction_xHI_mass"], MAE=m["MAE"],
                             phase_disagreement=m["phase_disagreement"], core_teacher=core["teacher"],
                             core_predicted=core["predicted"], core_TP=core["tp"], core_FP=core["fp"],
                             core_FN=core["fn"], core_IoU=core["iou"], core_recall=core["recall"],
                             nonzero_teacher=m["teacher_nonzero_cells"], nonzero_predicted=m["prediction_nonzero_cells"],
                             max_xHI=m["max_predicted_xHI"], low_k_complex_rms=m["low_k_residual_rms"],
                             worst_low_k_fractional_error=band["max_abs_error"],
                             defined_shells=band["defined"], shells_over_1pct=band["above_one_percent"],
                             relative_ledger=m["relative_photon_residual"]))
    with NamedTemporaryFile(mode="w", dir=path.parent, newline="", delete=False) as f:
        tmp = Path(f.name)
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def evaluate(root, seed):
    import prepare
    from research.pc_analytic_emulator import late_candidate as ref
    from research.pc_analytic_emulator.sweep_models import inference, search

    paths = prepare.frozen(root)
    models = {name: inference.load(path) for name, path in paths.items()}
    names = {"wavelet_mlp", "scattering_mlp"}
    if set(models) != names or any(seed in model["training_seeds"] for model in models.values()):
        raise ValueError("Expected both frozen architectures and a held-out seed")
    incumbent = models["wavelet_mlp"]["incumbent"]
    if any(model["incumbent"] != incumbent for model in models.values()):
        raise ValueError("Compared families must use the same frozen budget model")
    rows = sorted(prepare.records(root, seed), key=lambda r: -r["redshift"])
    expected = [v / 2 for v in range(40, 5, -1)] if seed == 95417 else [7., 6.5, 6.25, 6.]
    if [r["redshift"] for r in rows] != expected or any(r["seed"] != seed for r in rows):
        raise ValueError("Missing or duplicate epochs in the comparison")
    freeze = ref.read(root/"models"/"freeze.json")
    initials = {r["initial_conditions_sha256"] for r in rows}
    if len(initials) != 1 or initials.intersection(freeze["training_initial_conditions_sha256"].values()):
        raise ValueError("Inconsistent or reused initial conditions in the held-out series")
    out = root/"reports"
    out.mkdir(parents=True, exist_ok=True)
    hashes = {name: ref.sha(path) for name, path in paths.items()}
    cases = []
    for row in rows:
        z = row["redshift"]
        inputs, base, truth = search.checked(row, incumbent)
        ctx = inference.Context(incumbent, inputs, base, z, 256.)
        record = dict(seed=seed, z=z, IC_sha256=row["initial_conditions_sha256"], fields_sha256=row["sha256"],
                      methods={"frozen_v2": diagnostics(inputs, truth, base, 256.)})
        for name, model in models.items():
            pred = inference.predict(model, inputs, base, redshift=z, box_len=256., context=ctx)
            record["methods"][name] = diagnostics(inputs, truth, pred, 256.)
            if z in (6.5, 6.):
                dest = root/"predictions"/f"seed{seed}"/f"z{z:g}"/(name+".npz")
                save_arrays(dest, pred)
                record["methods"][name]["saved_prediction"] = str(dest.relative_to(root))
                record["methods"][name]["saved_prediction_sha256"] = ref.sha(dest)
        cases.append(record)
        print(f"Scored seed {seed} z={z:g}", flush=True)
    checks = {name: focus_checks(cases, name, seed) for name in sorted(models)}
    report = dict(complete=True, seed=seed, dimension=128, box_cMpc=256,
                  role="diagnosed realization" if seed == 95417 else "held-out validation realization",
                  observed_redshifts=expected, frozen_sha256=hashes, focus_checks=checks,
                  endpoint_gate_active=freeze["endpoint_gate_active"],
                  frozen_training_receipt_sha256=ref.sha(root/"models"/"freeze.json"),
                  all_snapshot_checks_passed={n:all(r["methods"][n]["passed"] for r in cases) for n in names},
                  epochs=cases)
    write_csv(out/f"seed{seed}.csv", cases)
    ref.write_json(out/f"seed{seed}.json", report)
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == "__main__":
    # Keep the installed native implementation in its original import context and
    # add the checkout for the fitted heads, as in the published campaign entry point.
    import research.pc_analytic_emulator as package
    package.__path__.insert(0, str(Path(__file__).resolve().parents[2]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(95417, 77021), required=True)
    args = parser.parse_args()
    evaluate(args.root.resolve(), args.seed)
