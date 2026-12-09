"""Submit a single native-input forecast and publish its result on a PBS worker."""

import hashlib
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from . import island_spatial_gadi as spatial
from . import island_successor_gadi as campaign
from . import island_v3_gadi_data as data

_WORKER = "research/pc_transfer_emulator/photon_accounting/island_distilled_gadi.pbs"


def _file_state(path: Path):
    """Identify a regular file using shared filesystem metadata on the submit host."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    if not path.is_file():
        raise ValueError(f"Expected a file at {path}")
    return [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _states(request):
    return [_file_state(Path(request[key])) for key in ("model", "input")]


def _published(owner, request, states):
    receipt = owner / "result.json"
    if not receipt.is_file() or None in states:
        return False
    saved = data.read_result(receipt)
    return (
        saved["request"] == request
        and saved["inputs"] == states
        and saved["forecast"] == _file_state(Path(request["output"]))
    )


def submit_prediction(
    repo: Path,
    revision: str,
    output: Path,
    runtime: Path,
    model_path: Path,
    input_path: Path,
    output_path: Path,
    redshift: float,
    box_len: float,
    periods: int,
    deps=(),
) -> str | None:
    """Submit the requested NPZ prediction or reuse its matching job or output."""
    paths = [Path(p).resolve() for p in (model_path, input_path, output_path)]
    model, native, dest = paths
    if dest in (model, native) or any(
        dest.exists() and p.exists() and dest.samefile(p) for p in (model, native)
    ):
        raise ValueError("Forecast output would overwrite the model or native input")
    z, box, p = float(redshift), float(box_len), int(periods)
    if not (math.isfinite(z) and z >= 0 and math.isfinite(box) and box > 0 and p > 0):
        raise ValueError("Invalid redshift, box length or path length for prediction")
    request = {
        "revision": revision,
        "runtime": str(Path(runtime).resolve()),
        "model": str(model),
        "input": str(native),
        "output": str(dest),
        "redshift": z,
        "box_len": box,
        "periods": p,
    }
    dest_key = hashlib.sha256(os.fsencode(dest)).hexdigest()
    owner = Path(output).resolve() / "predictions" / dest_key
    dependencies = tuple(d for d in deps if d)
    with campaign._lock(owner, "submit"):
        states = _states(request)
        if not dependencies and None in states:
            raise FileNotFoundError(paths[states.index(None)])
        cfg = {"request": request, "inputs": states}
        manifest = owner / "request.json"
        prior = data.read_result(manifest) if manifest.is_file() else None
        if prior is not None and prior != cfg:
            registry = owner / "successor_jobs.json"
            attempts = (
                campaign._read(registry).get("predict", []) if registry.exists() else []
            )
            if attempts and (job := campaign.current_job(attempts[-1])):
                if prior["request"] == request and all(
                    old is None or old == now
                    for old, now in zip(prior["inputs"], states, strict=True)
                ):
                    # The worker may already have read this manifest. Recheck its
                    # PBS parents even when missing inputs have since appeared.
                    cfg = prior
                else:
                    raise ValueError(
                        f"Forecast {dest} has a different active request in PBS job {job}"
                    )
        if _published(owner, request, states):
            return None
        if prior != cfg:
            campaign._save(manifest, data.signed(cfg))
        env = {
            "PC_DISTILLED_TASK": "predict",
            "PC_DISTILLED_OUTPUT": str(owner),
            "PC_DISTILLED_RUNTIME": request["runtime"],
            "PC_DISTILLED_REVISION": revision,
        }
        return campaign._launch(
            repo,
            revision,
            owner,
            "predict",
            _WORKER,
            env,
            dependencies,
            check_dependencies=True,
            resources="ncpus=1,mem=8GB,jobfs=1GB,walltime=01:00:00",
        )


def _current_worker(owner):
    job = os.getenv("PBS_JOBID")
    if not job:
        return True
    active = campaign._read(owner / "successor_jobs.json")["predict"][-1]
    # The submitter saves the attempt name before qsub returns the server ID.
    if active.get("job_id"):
        return active["job_id"] == job
    return active["name"] == os.getenv("PBS_JOBNAME")


def worker(owner: Path) -> None:
    """Run the model in its PBS allocation and atomically publish the forecast."""
    with campaign._lock(owner, "worker"):
        with campaign._lock(owner, "submit"):
            if not _current_worker(owner):
                return
            cfg = data.read_result(owner / "request.json")
        request, original = cfg["request"], cfg["inputs"]
        states = _states(request)
        if None in states or any(
            before is not None and before != now
            for before, now in zip(original, states, strict=True)
        ):
            raise ValueError(
                "Forecast inputs changed since PBS submission; submit the updated inputs again"
            )
        if _published(owner, request, states):
            return
        dest = Path(request["output"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as temp:
            staged = Path(temp) / "forecast.npz"
            spatial.main(
                [
                    "--model",
                    request["model"],
                    "--input",
                    request["input"],
                    "--output",
                    str(staged),
                    "--redshift",
                    str(request["redshift"]),
                    "--box-len",
                    str(request["box_len"]),
                    "--periods",
                    str(request["periods"]),
                ]
            )
            with campaign._lock(owner, "submit"):
                if not _current_worker(owner):
                    return
                if states != _states(request):
                    raise ValueError("Forecast inputs changed during prediction")
                staged.replace(dest)
                result = {
                    "request": request,
                    "inputs": states,
                    "forecast": _file_state(dest),
                }
                campaign._save(owner / "result.json", data.signed(result))
