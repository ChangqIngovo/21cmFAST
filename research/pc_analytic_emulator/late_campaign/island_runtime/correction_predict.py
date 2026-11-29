"""Apply a fitted native-to-PC spatial correction and audit the emitted-photon budget."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research.pc_analytic_emulator.late_campaign.island_runtime import residual_model


def mass(x, capacity):
    return float(np.sum(np.multiply(x, capacity, dtype=np.longdouble)) /
                 np.sum(capacity, dtype=np.longdouble))


def checked_budget(source, capacity, frozen, reserve):
    """Take the spatial target from deployment fields, checking the separate photon reserve."""
    target = mass(frozen, capacity)
    if reserve is None:  # Some diagnostic loaders have only the baseline field.
        return target
    emitted = np.sum(source, dtype=np.longdouble)
    atoms = np.sum(capacity, dtype=np.longdouble)
    if not np.isfinite(reserve) or reserve < 0 or not 0 <= target <= 1:
        raise ValueError("Invalid frozen photon budget")
    discrepancy = abs((1 - np.longdouble(target)) * atoms - (emitted - np.longdouble(reserve)))
    if discrepancy > max(1.e-12 * emitted, 32 * np.finfo(float).eps * atoms):
        raise ValueError("Frozen field and independently predicted unabsorbed photons disagree")
    return target


def reconstruct(bundle, name, native, source, capacity, frozen, target_mass, upper):
    """Shared evaluation and serving path, with no teacher argument."""
    if bundle.get("schema") != "pc-native-correction-1" or (bundle["dimension"],) * 3 != np.shape(native):
        raise ValueError("Correction model is incompatible with this grid")
    spatial_name = {"calibrated_learned_budget": "calibrated_correction",
                    "amplitude_learned_budget": "amplitude_correction"}.get(name, name)
    weights = bundle["models"][spatial_name]
    if name == "signed_correction":
        return residual_model.predict(weights, native, source, capacity, target_mass, upper=upper)
    if spatial_name == "calibrated_correction":
        from research.pc_analytic_emulator.late_campaign.island_runtime import residual_gain
        return residual_gain.predict(weights, native, source, capacity, frozen, target_mass, upper=upper)
    if spatial_name == "amplitude_correction":
        from research.pc_analytic_emulator.late_campaign.island_runtime import residual_amplitude
        return residual_amplitude.predict(weights, native, source, capacity, frozen, target_mass, upper=upper)
    raise ValueError(f"Unknown correction model {name}")


def serve(model_file, name, native_file, redshift, output, *, baseline=None, v2_release=None):
    from research.pc_analytic_emulator import late_candidate as ref
    from research.pc_analytic_emulator.late_validation import LEDGER_TOL

    model = ref.read(model_file)
    if model["frozen_budget_source"] != "frozen_v2" or not model.get("native_physics_identity"):
        raise ValueError("Serving requires weights fitted to verified native and frozen-v2 physics")
    n, box = model["dimension"], model["box_cMpc"]
    output, native_file = Path(output), Path(native_file)
    if (baseline is None) == (v2_release is None):
        raise ValueError("Supply exactly one frozen baseline or v2 release")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        if baseline is None:
            from highres_transfer import run_transfer
            if native_file.name != "source.npz":
                raise ValueError("Native snapshot must contain source.npz and native.json")
            stage = Path(tmp) / "v2"
            run_transfer(Path(v2_release), native_file.parent, stage, redshift=redshift, box_len=box)
            baseline = stage / "fields.npz"
        baseline = Path(baseline)
        identity, fields, frozen, seed = ref.snapshot(native_file, baseline, z=redshift, n=n, box=box)
        if identity != model["native_physics_identity"]:
            raise ValueError("Serving snapshot physics differs from the fitted model")
        native, source, cap = (fields[k] for k in ("native_es_xHI", "source", "capacity"))
        reserve = float(frozen["predicted_unabsorbed_photons"])
        target = checked_budget(source, cap, frozen["xHI"], reserve)
        upper = ref.local_bound(source, cap, redshift, box)
        if name in ("calibrated_learned_budget", "amplitude_learned_budget"):
            from research.pc_analytic_emulator.late_campaign.island_runtime import correction_budget
            target, reserve = correction_budget.predict(
                model["budget_model"], native, source, cap, frozen["xHI"], reserve, upper)
        neutral = reconstruct(model, name, native, source, cap, frozen["xHI"], target, upper)
        ions = 1. - neutral
        absorbed = np.sum(np.multiply(ions, cap, dtype=np.longdouble))
        emitted = np.sum(source, dtype=np.longdouble)
        residual = abs(emitted - absorbed - np.longdouble(reserve))
        if not (np.isfinite(neutral).all() and np.all((neutral >= 0) & (neutral <= upper))
                and residual <= LEDGER_TOL * emitted):
            raise FloatingPointError("Prediction violates the local bounds or the frozen photon ledger")
        staged = Path(tmp) / "correction.npz"
        np.savez_compressed(staged, xHI=neutral, xHII=ions, delta_xHI=neutral-native,
                            predicted_unabsorbed_photons=reserve, field_absorbed_photons=float(absorbed),
                            relative_photon_residual=float(residual/emitted) if emitted else 0.,
                            seed=seed, redshift=redshift, model=name, model_sha256=ref.sha(model_file),
                            native_sha256=ref.sha(native_file), frozen_fields_sha256=ref.sha(baseline))
        os.link(staged, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", required=True, type=Path)
    parser.add_argument("--model", choices=("signed_correction", "calibrated_correction",
                                           "amplitude_correction", "calibrated_learned_budget",
                                           "amplitude_learned_budget"), required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--redshift", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--baseline", type=Path)
    budget.add_argument("--v2-release", type=Path)
    args = parser.parse_args()
    serve(args.model_file, args.model, args.native, args.redshift, args.output,
          baseline=args.baseline, v2_release=args.v2_release)
