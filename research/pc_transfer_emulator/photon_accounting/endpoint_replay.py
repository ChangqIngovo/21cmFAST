"""Re-evaluate the historical seed 105242, z=6 endpoint with the unchanged campaign metrics."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from research.pc_analytic import packed_reference
from research.pc_transfer_emulator.causal_opaque import series
from research.pc_transfer_emulator.fesc_validation.protocol import MODEL_SHA256
from research.pc_transfer_emulator.native_replay.replay import TEMPLATE, TEMPLATE_SHA, fingerprint
from research.pc_transfer_emulator.opacity_network import hybrid
from research.pc_transfer_emulator.photon_accounting.finite_learned import solve_frozen
from research.pc_transfer_emulator.redshift_training.evaluate import native_run
from research.pc_transfer_emulator.validated.run import write

SEED, Z, BOX = 105242, 6., 256.
HISTORICAL = {
    "teacher_mass": 2.6124453939229452e-21, "teacher_volume": 3.65282958503417e-21,
    "native_MAE": 0.00955979656626127, "baseline_predicted_mass": 0.,
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fields_from_archive(path):
    run = native_run(path.parent, SEED)
    record = json.loads(path.with_suffix(".json").read_text())
    if (run["identity"].get("astro_overrides") or record["z"] != Z or record["identity"] != run["identity"]
            or record["initial_density_sha256"] != run["initial_density_sha256"]
            or record["archive_sha256"] != digest(path)):
        raise ValueError("Input does not match its frozen seed 105242, z=6 receipt")
    with np.load(path, allow_pickle=False) as data:
        fields = {name: data[name] for name in ("s", "c", "x")}
    if any(a.shape != (128,)*3 for a in fields.values()) or fingerprint(fields) != record["array_sha256"]:
        raise ValueError("Input arrays disagree with the frozen N128 receipt")
    return fields, dict(source="campaign_native_archive", archive_sha256=record["archive_sha256"],
                        template_sha256=TEMPLATE_SHA, initial_density_sha256=run["initial_density_sha256"])


def fields_from_native(library, headers, tables):
    from tools.validate_lagrangian_slope import Native, check

    if digest(TEMPLATE) != TEMPLATE_SHA:
        raise ValueError("Regeneration requires the original production template")
    astro = json.loads(TEMPLATE.read_text())["astro_params"]
    native = Native(library, 128, headers, TEMPLATE, tables)
    ic, initial = native.box("InitialConditions", True)
    check(native.c.ComputeInitialConditions(SEED, ic), "ComputeInitialConditions")
    density, evolved = native.box("PerturbedField", True)
    check(native.c.ComputePerturbedField(Z, ic, density), "ComputePerturbedField")
    src, photons = native.source(ic, density, Z, astro["ALPHA_ESC"], astro["POP2_ION"])
    _, x = native.ionize(ic, density, src, Z, 0)
    return dict(s=photons["n_ion"], c=1. + evolved["density"].astype(float), x=x), dict(
        source="native_c_abi_regeneration", template_sha256=TEMPLATE_SHA,
        binary_sha256=digest(library), initial_density_sha256=hashlib.sha256(initial["hires_density"]).hexdigest(),
        log10_fesc10=astro["F_ESC10_ACG"], alpha_esc=astro["ALPHA_ESC"], POP2_ION=astro["POP2_ION"])


def evaluate(fields, provenance, model_path, expected_sha256, threads):
    if digest(model_path) != expected_sha256:
        raise ValueError("Model does not match the requested SHA-256")
    x, s, c = (fields[key] for key in ("x", "s", "c"))
    t, ta = packed_reference.solve(s, c, box_len=BOX, redshift=Z, threads=threads)
    b, reserve, ba = hybrid.predict(json.loads(model_path.read_text()), s, c, Z, box=BOX, threads=threads)
    inventory = {}
    f, fa = solve_frozen(s, c, redshift=Z, box_len=BOX, threads=threads,
                         model_path=model_path, expected_sha256=expected_sha256, inventory=inventory)
    return summarize(fields, provenance, expected_sha256, t, ta, b, reserve, ba, f, fa, inventory["absorbed"])


def summarize(fields, provenance, model_sha, teacher, teacher_audit, baseline, reserve,
              baseline_audit, finite, finite_audit, absorbed_inventory):
    x, s, c = (fields[key] for key in ("x", "s", "c"))
    out = dict(seed=SEED, z=Z, box_cMpc=BOX, side=128, highres_side=384,
               model_sha256=model_sha, campaign_model=model_sha == MODEL_SHA256,
               finite_readout_convention="1 - absorbed / capacity",
               native=dict(provenance, array_sha256=fingerprint(fields)), historical=HISTORICAL)
    comparison = dict(teacher_mass=float(np.average(teacher, weights=c)),
                      teacher_volume=float(teacher.mean()), native_MAE=float(np.abs(x-teacher).mean()))
    out["teacher"] = dict(comparison, positive_cells=int(np.count_nonzero(teacher)),
                          maximum_xHI=float(teacher.max()), ledger=teacher_audit["relative_photon_residual"],
                          emitted=teacher_audit["emitted"], absorbed=teacher_audit["absorbed"],
                          escaped=teacher_audit["escaped_photons"], unprocessed=teacher_audit["unresolved_photons"])
    if 0 < out["teacher"]["positive_cells"] <= 8:
        out["teacher"]["positive_grid_cells"] = [
            {"index": loc.tolist(), "xhi": float(teacher[tuple(loc)])} for loc in np.argwhere(teacher > 0)
        ]
    out["reproduces_historical_teacher_scalars"] = all(
        math.isclose(number, HISTORICAL[key], rel_tol=1.e-8, abs_tol=0.) for key, number in comparison.items())
    keep = ("strict_pass", "strict_failures", "MAE", "predicted_mass", "core_fp", "core_fn", "false_saturation",
            "missed_saturation", "worst_low_k_fractional_error", "worst_normalized_low_k_fractional_error",
            "both_power_pass", "relative_ledger")
    if not np.array_equal(1. - absorbed_inventory / c, finite):
        raise ValueError("Observable differs from the canonical finite-transport readout")
    alternative = (c - absorbed_inventory) / c
    finite_reserve = finite_audit["escaped"] + finite_audit["unprocessed"]
    for name, pred, reservoir, audit in (
        ("baseline_projection", baseline, reserve, baseline_audit),
        ("finite_readout", finite, finite_reserve, finite_audit),
        ("alternative_deficit_over_capacity", alternative, finite_reserve, finite_audit),
    ):
        metrics = series.score_field(SEED, Z, BOX, x, s, c, teacher, pred, reservoir)
        row = {key: metrics[key] for key in keep}
        row.update(positive_cells=int(np.count_nonzero(pred)), maximum_xHI=float(pred.max()),
                   signed_raw_ledger=audit["signed_raw_ledger"])
        if abs(row["signed_raw_ledger"]) > 1.e-10 or out["teacher"]["ledger"] > 1.e-10:
            row["strict_failures"] = row["strict_failures"] + ["transport_ledger"]
            row["strict_pass"] = False
        if name == "baseline_projection":
            total_s = s.sum(dtype=np.longdouble)
            total_c = c.sum(dtype=np.longdouble)
            row["unclipped_global_target_mass"] = float(1. - (total_s - reserve) / total_c)
        if name == "finite_readout":
            row.update({k: audit[k] for k in ("emitted", "absorbed", "escaped", "unprocessed")})
        out[name] = row
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--native", type=Path, help="Original z6.npz with native_run.json and z6.json")
    inputs.add_argument("--library", type=Path, help="Reconstruct input via compiled native C ABI")
    parser.add_argument("--headers", type=Path)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-sha256", default=MODEL_SHA256)
    parser.add_argument("--threads", type=int, default=32, choices=range(1, 33), metavar="1..32")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.native:
        fields, provenance = fields_from_archive(args.native)
    else:
        if args.headers is None or args.tables is None:
            parser.error("--library requires --headers and --tables")
        fields, provenance = fields_from_native(args.library, args.headers, args.tables)
    report = evaluate(fields, provenance, args.model, args.model_sha256, args.threads)
    write(args.output, report)
    print(args.output)


if __name__ == "__main__":
    main()
