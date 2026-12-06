"""Replay the frozen L-INTEGRAL native inputs through stock 21cmFAST."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

TEMPLATE = Path(__file__).with_name("native_template.json")
TEMPLATE_SHA = "7c93405fa21ba7a8f4f5555a6c34c5eb07f44744f26ce8300d5cc9546cfe7740"
EPOCHS = sorted({i/2 for i in range(6,41)} | {i/10 for i in range(60,71)}
                | {6.15,6.25,6.275,6.325,6.35}, reverse=True)
DTYPES = {"x":"<f4", "s":"<f4", "c":"<f8"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(fields):
    """Hash array values independently of npz timestamps and float promotion."""
    return {key: hashlib.sha256(np.ascontiguousarray(fields[key], dtype=dt)).hexdigest()
            for key, dt in DTYPES.items()}


def replay(seed, n, hires, box, epochs, output, *, astro_overrides=None):
    from py21cmfast.drivers.coeval import generate_coeval
    from py21cmfast.drivers.single_field import compute_initial_conditions
    from py21cmfast.io.caching import OutputCache
    from research.pc_analytic.campaign import native_inputs_for_seed
    from research.pc_native_rt.workflow import _native_inputs, _runtime_identity
    from research.pc_reconsidered.native_driver import from_native_coeval

    if not (seed > 0 and n > 0 and hires >= n and box > 0 and np.isfinite(box)):
        raise ValueError("Expected a positive seed and box with DIM >= HII_DIM > 0")
    if not epochs or len(set(epochs)) != len(epochs) or any(not 3 <= z <= 20 for z in epochs):
        raise ValueError("Supply distinct coeval redshifts in [3,20]")
    if digest(TEMPLATE) != TEMPLATE_SHA:
        raise ValueError("Frozen native template identity changed")
    template = json.loads(TEMPLATE.read_text())
    if astro_overrides is not None:
        if not astro_overrides or set(astro_overrides) - template["astro_params"].keys():
            raise ValueError("Expected overrides of existing native astro_params")
        template["astro_params"].update(astro_overrides)
    output.mkdir(exist_ok=True, parents=True)
    config = dict(dimension=n, highres_dimension=hires, box_len=box, threads=1)
    identity = dict(seed=seed, geometry=config, native_template_sha256=TEMPLATE_SHA,
                    native_runtime=_runtime_identity())
    if astro_overrides is not None:
        identity["astro_overrides"] = dict(astro_overrides)
    with (output/"replay.lock").open("a") as lock, TemporaryDirectory(dir=output) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with_dir = Path(tmp)
        path = with_dir/"native_inputs.json"
        path.write_text(json.dumps(native_inputs_for_seed(template, config, seed)))
        inputs, _ = _native_inputs(dict(config, native_inputs_json=str(path)), seed)
        manifest = output/"native_run.json"
        if manifest.exists():
            record = json.loads(manifest.read_text())
            if record["identity"] != identity:
                raise ValueError(f"Output belongs to a different native run: {output}")
        else:
            if any(output.glob("z*.npz")) or any(output.glob("z*.json")):
                raise ValueError(f"Choose a new folder for native replay: {output}")
            record = None
        needed = []
        for z in epochs:
            archive = output/f"z{z:g}.npz"
            receipt = archive.with_suffix(".json")
            if not receipt.exists():
                needed.append(z)
                continue
            info = json.loads(receipt.read_text())
            if (info["identity"] != identity or info["z"] != z or
                    digest(archive) != info["archive_sha256"]):
                raise ValueError(f"Different or damaged native snapshot at {archive}")
        if not needed:
            return
        cache = OutputCache(with_dir)
        initial = compute_initial_conditions(inputs=inputs, regenerate=True, write=False, cache=cache)
        ic_hash = hashlib.sha256(np.ascontiguousarray(initial.get("hires_density"))).hexdigest()
        if record is None:
            tmp_manifest = with_dir/"native_run.json"
            tmp_manifest.write_text(json.dumps(dict(identity=identity,
                                                   initial_density_sha256=ic_hash), indent=2)+"\n")
            os.replace(tmp_manifest, manifest)
        elif record["initial_density_sha256"] != ic_hash:
            raise ValueError("Resumed initial-condition field differs from stored native run")
        saved = set()
        for coeval, requested in generate_coeval(
            inputs=inputs, initial_conditions=initial, out_redshifts=sorted(needed, reverse=True),
            regenerate=True, write=False, cache=cache, progressbar=False,
        ):
            if not requested:
                continue
            z = float(coeval.redshift)
            if z not in needed or z in saved:
                raise ValueError(f"Unexpected native coeval at z={z:g}")
            native = from_native_coeval(coeval)
            fields = dict(x=np.asarray(coeval.ionized_box.get("neutral_fraction"), dtype="<f4"),
                          s=native.source.astype("<f4"), c=native.capacity.astype("<f8",copy=False))
            if (any(a.shape != (n,n,n) or not np.all(np.isfinite(a)) for a in fields.values())
                    or not np.all(fields["c"] > 0) or np.any((fields["x"] < 0) | (fields["x"] > 1))
                    or not np.array_equal(fields["s"], native.source)):
                raise ValueError(f"Invalid native inputs at z={z:g}")
            archive = output/f"z{z:g}.npz"
            stage = with_dir/"snapshot.npz"
            np.savez(stage, **fields)
            info = dict(identity=identity, z=z, initial_density_sha256=ic_hash,
                        array_sha256=fingerprint(fields), archive_sha256=digest(stage))
            staged_receipt = with_dir/"receipt.json"
            staged_receipt.write_text(json.dumps(info, indent=2)+"\n")
            os.replace(stage, archive)
            os.replace(staged_receipt, archive.with_suffix(".json"))
            saved.add(z)
            print(f"Saved seed={seed} z={z:g} at {archive}", flush=True)
        if saved != set(needed):
            raise ValueError(f"Missing requested redshifts: {sorted(set(needed)-saved)}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--dimension", type=int, default=128)
    cli.add_argument("--hires", type=int, default=384)
    cli.add_argument("--box", type=float, default=256.)
    cli.add_argument("--redshifts", nargs="+", type=float, default=EPOCHS)
    arg = cli.parse_args()
    replay(arg.seed, arg.dimension, arg.hires, arg.box, arg.redshifts, arg.output)
