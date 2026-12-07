"""Generate and time a complete stock 21cmFAST coeval series at a specified fesc."""
import argparse
import fcntl
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from research.pc_transfer_emulator.gadi_campaign.protocol import redshifts
from research.pc_transfer_emulator.native_replay import replay as native

GEOMETRY = {"dimension": 128, "highres_dimension": 384, "box_len": 256., "threads": 1}


def escape_parameters(log10_fesc10, alpha_esc):
    if not (math.isfinite(log10_fesc10) and log10_fesc10 <= 0 and math.isfinite(alpha_esc)):
        raise ValueError("Expected a finite log10 escape fraction <= 0 and a finite slope")
    return {"F_ESC10_ACG": float(log10_fesc10), "ALPHA_ESC": float(alpha_esc)}


def read_native_timing(output, seed, log10_fesc10, alpha_esc):
    """Read the production time that was recorded before the series was published."""
    record = json.loads((output / "native_run.json").read_text())
    timing = json.loads((output / "native_timing.json").read_text())
    identity = record["identity"]
    params = escape_parameters(log10_fesc10, alpha_esc)
    if (identity["seed"] != seed or identity["geometry"] != GEOMETRY
            or identity["native_template_sha256"] != native.TEMPLATE_SHA
            or identity["astro_overrides"] != params or timing["astro_params"] != params
            or timing["seed"] != seed or timing["redshifts"] != list(redshifts())
            or timing["initial_density_sha256"] != record["initial_density_sha256"]
            or timing["native_run_sha256"] != native.digest(output / "native_run.json")
            or not math.isfinite(timing["native_seconds"]) or timing["native_seconds"] <= 0):
        raise ValueError(f"Native run or timing receipt differs from the requested series at {output}")
    return timing


def generate(seed, log10_fesc10, alpha_esc, output):
    """Publish all coevals with one cold-generation wall time. Reruns retain that time."""
    from research.pc_native_rt.workflow import _runtime_identity

    params = escape_parameters(log10_fesc10, alpha_esc)
    epochs = list(redshifts())
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with (output.parent / f"{output.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            timing = read_native_timing(output, seed, log10_fesc10, alpha_esc)
            record = json.loads((output / "native_run.json").read_text())
            if _runtime_identity() != record["identity"]["native_runtime"]:
                raise ValueError(f"Native runtime differs from the saved series at {output}")
            for z in epochs:
                path = output / f"z{z:g}.npz"
                receipt = json.loads(path.with_suffix(".json").read_text())
                if (receipt["z"] != z or receipt["archive_sha256"] != native.digest(path)
                        or receipt["identity"] != record["identity"]
                        or receipt["initial_density_sha256"] != record["initial_density_sha256"]):
                    raise ValueError(f"Cached native coeval failed verification at {path}")
            return timing

        with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as tmp:
            stage = Path(tmp) / "native"
            start = perf_counter()
            native.replay(seed, GEOMETRY["dimension"], GEOMETRY["highres_dimension"],
                          GEOMETRY["box_len"], epochs, stage, astro_overrides=params)
            elapsed = perf_counter() - start
            record = json.loads((stage / "native_run.json").read_text())
            timing = {"seed": seed, "astro_params": params, "redshifts": epochs,
                      "initial_density_sha256": record["initial_density_sha256"],
                      "native_run_sha256": native.digest(stage / "native_run.json"),
                      "native_seconds": elapsed,
                      "scope": "Uncached native coeval series including IC generation, extraction and archive I/O"}
            (stage / "native_timing.json").write_text(json.dumps(timing, indent=2, allow_nan=False) + "\n")
            read_native_timing(stage, seed, log10_fesc10, alpha_esc)
            stage.rename(output)
            return timing


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", required=True, type=int)
    cli.add_argument("--log10-fesc10", required=True, type=float)
    cli.add_argument("--alpha-esc", required=True, type=float)
    cli.add_argument("--output", required=True, type=Path)
    timing = generate(**vars(cli.parse_args()))
    print(f"Verified seed {timing['seed']} at {timing['astro_params']}, "
          f"{len(timing['redshifts'])} coevals generated in {timing['native_seconds']:.2f} s")


if __name__ == "__main__":
    main()
