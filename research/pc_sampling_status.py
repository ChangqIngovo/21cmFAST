"""Inspect the 3/6/12-seed Gadi run from a login node, including finished jobs."""
import argparse
import os
import re
import subprocess
from collections import deque
from pathlib import Path
from shutil import which


RUNS = Path("/g/data/qp00/sz4640/21cmfast_runs")
STAGES = ("fit_3", *(f"prepare_{s}" for s in (77014, 77015, 77016)), "fit_6",
          *(f"prepare_{s}" for s in (77017, 77018, 77019, 77020, 77022, 77023)),
          "fit_12", "compare")


def scheduler(job_id):
    if not which("qstat"):
        return {}, "qstat unavailable"
    for flag in ("-f", "-xf"):
        result = subprocess.run(["qstat", flag, job_id], capture_output=True, text=True)
        if result.returncode == 0:
            fields, key = {}, None
            for line in result.stdout.splitlines():
                attr = re.match(r"^\s*([\w.]+)\s+=\s*(.*)$", line)
                if attr:
                    key, value = attr.groups()
                    fields[key] = value.strip()
                elif key and line.startswith("\t"):
                    fields[key] += line.strip()
            return fields, ""
        error = (result.stderr or result.stdout).strip()
        if flag == "-f" and not any(s in error.lower() for s in ("job has finished", "unknown job id")):
            break
    return {}, error


def local_log(logs, value):
    if not value:
        return None
    path = Path(value.split(":", 1)[-1])
    if path.is_absolute() and path.parent == logs and path.is_file():
        return path
    return None


def tail(path, count):
    # PBS writes the accounting footer at the end, even for very long output.
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - 65536))
        return list(deque(stream.read().decode(errors="replace").splitlines(), maxlen=count))


def job_logs(logs, stage, job_id, fields):
    out = local_log(logs, fields.get("Output_Path"))
    err = local_log(logs, fields.get("Error_Path"))
    if not out and not err:
        # A retried stage has several timestamps. Only use a log whose PBS
        # accounting footer identifies the job recorded by the launcher.
        for path in sorted(logs.glob(f"{stage}_*.out"), reverse=True):
            if any(line.split(":", 1)[-1].strip() == job_id for line in tail(path, 32)
                   if line.lstrip().startswith("Job Id:")):
                out = path
                break
    if out and not err and out.with_suffix(".err").is_file():
        err = out.with_suffix(".err")
    if err and not out and err.with_suffix(".out").is_file():
        out = err.with_suffix(".out")
    return err, out


def receipt(root, stage):
    marker = root / "jobs" / f"{stage}.sha256"
    if not marker.is_file():
        return None
    check = subprocess.run(["sha256sum", "-c", "--quiet", str(marker)], cwd=root,
                           capture_output=True, text=True)
    return "VERIFIED" if check.returncode == 0 else "INVALID_RECEIPT"


def inspect(root, baseline):
    print(f"Sampling run: {root}")
    if not (root / "jobs").is_dir():
        print("Sampling jobs directory missing. Checking the original run used at submission:")
        inputs = baseline / "code/inputs.txt"
        print(f"  {inputs}  {'FOUND' if inputs.is_file() else 'MISSING'}")
        for stage in ("prepare_77011", "prepare_77012", "prepare_77013", "prepare_88231", "evaluate_0"):
            print(f"  {baseline}/jobs/{stage}.sha256  {receipt(baseline, stage) or 'MISSING'}")
        return
    details = None
    for stage in STAGES:
        marker = root / "jobs" / f"{stage}.id"
        job_id = marker.read_text().strip() if marker.is_file() else ""
        state = receipt(root, stage)
        fields, note = {}, ""
        logs = (None, None)
        if not state and job_id:
            fields, note = scheduler(job_id)
            state = fields.get("job_state", "NO_RECEIPT")
            if state in ("F", "X", "C"):
                code = fields.get("Exit_status")
                state = "FAILED" if code not in (None, "0") else "NO_RECEIPT"
                note = f"PBS exit={code or 'unknown'}"
        if state in ("FAILED", "NO_RECEIPT", "INVALID_RECEIPT") and job_id:
            logs = job_logs(root / "logs", stage, job_id, fields)
            if state == "NO_RECEIPT" and logs[1]:
                for line in tail(logs[1], 32):
                    match = re.fullmatch(r"\s*Exit Status:\s*(-?\d+)\s*", line)
                    if match:
                        note = f"PBS log exit={match[1]}"
                        if int(match[1]) != 0:
                            state = "FAILED"
                        break
        print(f"{stage:<15} {state or 'NOT_SUBMITTED':<16} {job_id}  {note}".rstrip())
        if details is None and any(logs):
            details = logs
    if details:
        for path in details:
            if path:
                print(f"\n{path}")
                print("\n".join(tail(path, 18)))
    for size in (3, 6, 12):
        path = root / "fits" / f"n{size}" / "rows.csv"
        if path.is_file():
            print(f"Fit result: {path}")
    final = root / "reports" / "learning_curve.csv"
    print(f"Learning curve: {final}" if final.is_file() else "Learning curve not yet published.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=os.environ.get("PC_SAMPLING_ROOT", RUNS / "pc_neural_L256_N128_sampling_v1"))
    parser.add_argument("--baseline-root", type=Path,
                        default=os.environ.get("PC_NEURAL_ROOT", RUNS / "pc_neural_L256_N128_v1"))
    args = parser.parse_args()
    inspect(args.root.resolve(), args.baseline_root.resolve())
