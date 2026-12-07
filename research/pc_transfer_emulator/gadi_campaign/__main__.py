"""Submit or inspect the Gadi 64-seed campaign with Python's standard library."""

import argparse
import fcntl
import getpass
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from .protocol import MODEL_PATH, MODEL_SHA256, design


def read_manifest(path: Path) -> dict:
    """Read a frozen manifest and verify that the local reader supports the design."""
    manifest = json.loads(path.read_text())
    commit = manifest.get("commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"Invalid code revision in {path}")
    if manifest != design(commit):
        raise ValueError(f"Campaign protocol differs from the manifest in {path}")
    return manifest


def prepare(root: Path, repo: Path) -> str:
    """Pin the code and model once and let subsequent submissions resume that revision."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "campaign.json"
    with (root / "manifest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            commit = read_manifest(path)["commit"]
        else:
            commit = subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD^{commit}"], text=True
            ).strip()
        weights = subprocess.check_output(["git", "-C", str(repo), "show", f"{commit}:{MODEL_PATH}"])
        if hashlib.sha256(weights).hexdigest() != MODEL_SHA256:
            raise ValueError("The selected commit does not contain the frozen 17 model coefficients")
        if not path.exists():
            with NamedTemporaryFile("w", dir=root, delete=False) as tmp:
                json.dump(design(commit), tmp, indent=2)
                tmp.write("\n")
            os.replace(tmp.name, path)
    return commit


def main() -> int:
    """Run the requested login-node operation and print its output location."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("submit", "status"))
    default = Path("/g/data/qp00") / getpass.getuser() / "21cmfast_runs" / "pc_relu_L256_64seeds_v1"
    parser.add_argument("--root", type=Path, default=os.environ.get("PC_VALIDATION_ROOT", default))
    parser.add_argument("--lanes", type=int, default=4, help="Independent 32-CPU PBS job chains")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if args.action == "status":
        from .report import report

        manifest = root / "campaign.json"
        if not manifest.is_file():
            print(f"Campaign has not been submitted at {root}", file=sys.stderr)
            return 2
        return report(root, read_manifest(manifest)["commit"])

    from .submit import submit

    if not 1 <= args.lanes <= 64:
        parser.error("--lanes must be in [1, 64]")
    if shutil.which("qsub") is None:
        parser.error("qsub is unavailable. Run submit in your Gadi login shell.")
    parent = Path(os.environ.get("PC_LATE_PARENT", "/g/data/qp00/sz4640/21cmfast_runs/pc32_L256_64seeds_portable_v1"))
    for name in ("runtime.env", "python_path.txt", "compiler_path.txt", "native_source_path.txt"):
        if not (parent / name).is_file():
            parser.error(f"Missing {parent / name}. Use PC_LATE_PARENT to select the portable runtime.")
    repo = Path(__file__).resolve().parents[3]
    commit = prepare(root, repo)
    print(f"Campaign output: {root / 'campaigns' / commit}", flush=True)
    return submit(root, repo, commit, args.lanes)


if __name__ == "__main__":
    sys.exit(main())
