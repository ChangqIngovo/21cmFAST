"""Run one frozen island prediction directly from a native coeval snapshot."""
import argparse
import os
from pathlib import Path
import tempfile

import numpy as np

import experiment
import select_candidate


def serve(root, native, z, dest, baseline, v2_release, method=None):
    parents, weights, seal = experiment.frozen(root)
    from island_runtime import model
    from research.pc_analytic_emulator import late_candidate as reference
    from research.pc_analytic_emulator.sweep_models import inference

    if method is None:
        selection = select_candidate.load_selection(root)
        method = selection["selected_model"]
        if method is None:
            raise ValueError("No method passed full-history development checks. Specify --model for an experimental prediction.")
    wave = parents["wavelet_mlp"]
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        if baseline is None:
            from highres_transfer import run_transfer

            if native.name != "source.npz":
                raise ValueError("Expected a native source.npz with its native.json")
            run_transfer(v2_release, native.parent, stage / "v2", redshift=z, box_len=experiment.BOX)
            baseline = stage / "v2" / "fields.npz"
        ident, inputs, base, seed = reference.snapshot(native, baseline, z=z,
                                                      n=experiment.DIM, box=experiment.BOX)
        if ident != wave["incumbent"]["identity"]:
            raise ValueError("Input physics differs from training")
        if method == "frozen_v2":
            result = base
        elif method in parents:
            result = inference.predict(parents[method], inputs, base, redshift=z, box_len=experiment.BOX)
        else:
            anchor = inference.predict(wave, inputs, base, redshift=z, box_len=experiment.BOX)
            result = model.predict(weights, inputs, base, anchor, z, experiment.BOX, variant=method)
        folder = stage / "prediction"
        folder.mkdir()
        fields = folder / "fields.npz"
        np.savez_compressed(fields, **inputs, **{k: result[k] for k in (*reference.FIELD_ARRAYS,
                                                                        *reference.SCALARS)})
        report = dict(seed=seed, redshift=z, model=method, field_sha256=reference.sha(fields),
                      fit_receipt_sha256=reference.sha(root / "models" / "freeze.json"),
                      native_sha256=reference.sha(native), island_weights_sha256=seal["island_weights_sha256"],
                      saved_field_photon_ledger=reference._saved_ledger(fields, inputs),
                      teacher_calls_in_inference=0, complete=True)
        reference.write_json(folder / "report.json", report)
        os.rename(folder, dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--native", type=Path, required=True)
    cli.add_argument("--redshift", type=float, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--model", choices=("frozen_v2", "wavelet_mlp", "scattering_mlp", "anchor_rank", "ordinal"))
    src = cli.add_mutually_exclusive_group(required=True)
    src.add_argument("--baseline", type=Path)
    src.add_argument("--v2-release", type=Path)
    args = cli.parse_args()
    serve(args.root, args.native, args.redshift, args.output, args.baseline, args.v2_release, args.model)
