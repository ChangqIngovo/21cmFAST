"""Run a trained neural emulator on a single native ES snapshot, without a PC teacher."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research.pc_analytic_emulator.late_candidate import hash_json, local_bound, sha
from research.pc_analytic_emulator.late_validation import LEDGER_TOL
from research.pc_analytic_emulator.predict import _read_inputs

INFERENCE_SOURCES = ("network.py", "field.py", "budget.py", "projection.py", "encoder.py",
                     "native_angle.cpp", "arrival_readout.py", "chronology.py", "arrival_ranks.cpp")


def model_source_hashes(*, training=False):
    names = (*INFERENCE_SOURCES, "loss.py") if training else INFERENCE_SOURCES
    return {name: sha(Path(__file__).with_name(name)) for name in names}


def bounded_field(field, upper):
    """Remove roundoff at the physical limits before scoring or exporting the cube."""
    tol = 32.*np.finfo(float).eps
    if not np.all((field >= -tol) & (field <= upper + tol)):
        raise FloatingPointError("Output exceeds the local neutral-fraction bounds")
    return np.clip(field, 0., upper)


def physics_identity(meta):
    identity = meta["identity"]
    opts = dict(identity["inputs"])
    opts.pop("random_seed")
    sim = dict(opts["simulation_options"])
    sim.pop("N_THREADS", None)
    opts["simulation_options"] = sim
    return dict(native_physics=hash_json(opts), native_extension_sha256=identity["extension_sha256"])


def serve(model_file, native_file, output):
    from . import network

    model_file, native_file, output = map(Path, (model_file, native_file, output))
    if output.exists():
        raise FileExistsError(output)
    model = json.loads(model_file.read_text())
    provenance = model.pop("training_provenance")
    weight_hash = model.pop("weights_sha256")
    if hash_json(model) != weight_hash:
        raise ValueError("Saved weights differ from the training receipt")
    for name, digest in model_source_hashes().items():
        if digest != provenance["training_code_sha256"].get(name):
            raise ValueError(f"Inference implementation differs from the training receipt: {name}")
    meta = json.loads(native_file.with_name("native.json").read_text())
    if physics_identity(meta) != provenance["physics_identity"]:
        raise ValueError("Native physics differs from the training inputs")
    fields, names = _read_inputs(native_file)
    for name, a in fields.items():
        if hashlib.sha256(np.ascontiguousarray(a)).hexdigest() != meta["array_sha256"][names[name]]:
            raise ValueError(f"Native array differs from its receipt: {name}")
    x, s, c = (fields[k] for k in ("native_es_xHI", "source", "capacity"))
    opts = meta["identity"]["inputs"]
    sim = opts["simulation_options"]
    z, box = float(meta["identity"]["redshift"]), float(sim["BOX_LEN"])
    if x.shape != (sim["HII_DIM"],)*3:
        raise ValueError("Native array shape differs from its recorded geometry")
    upper = local_bound(s, c, z, box)
    y, reserve = network.predict(model, x, s, c, z, upper, box_len=box)
    y = bounded_field(y, upper)
    ion = 1. - y
    emitted = np.sum(s, dtype=np.longdouble)
    absorbed = np.sum(np.multiply(c, ion, dtype=np.longdouble))
    residual = abs(emitted - absorbed - reserve)
    if not np.isfinite(reserve) or reserve < 0. or not residual <= emitted * LEDGER_TOL:
        raise FloatingPointError("Output failed bounds or independent photon-ledger check")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "neural.npz"
        np.savez_compressed(staged, xHI=y, xHII=ion, delta_xHI=y-x, predicted_unabsorbed_photons=reserve,
                            field_absorbed_photons=float(absorbed), seed=int(opts["random_seed"]),
                            redshift=z, relative_photon_residual=float(residual/emitted) if emitted else 0.,
                            model_sha256=sha(model_file), native_sha256=sha(native_file))
        os.link(staged, output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True, type=Path)
    cli.add_argument("--native", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    serve(args.model, args.native, args.output)
