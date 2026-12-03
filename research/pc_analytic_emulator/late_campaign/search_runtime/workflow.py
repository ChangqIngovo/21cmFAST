"""Freeze, submit, and verify a model search on matched Gadi coeval fields."""
import argparse
import contextlib
import datetime
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
PACKAGE = CAMPAIGN.parent
STAGES = ("submit", "generate", "fit", "select", "regression", "blind", "decision")
VARIABLES = ("PC_LATE_CODE", "PC_LATE_ROOT", "PC_LATE_PARENT", "PC_LATE_SERIES", "PC_LATE_V2",
             "PC_LATE_REGRESSION", "PC_LATE_FIELD_CACHE", "PC_LATE_STAGE", "PC_LATE_SEED")


def _source(name):
    spec = importlib.util.spec_from_file_location("pc_search_" + name, CAMPAIGN / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


archive = _source("campaign")
assessment = _source("report")
read, digest, freeze = archive.read, archive.digest, archive.freeze
SPLITS = dict(archive.SPLITS, blind=(341401, 341402))


def paths():
    return {k: Path(os.environ["PC_LATE_" + k.upper()]).resolve()
            for k in ("root", "parent", "series", "v2", "regression", "field_cache")}


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    os.replace(tmp.name, path)


def link_frozen(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, dest)
    except FileExistsError:
        if digest(source) != digest(dest):
            raise ValueError(f"Conflicting published file at {dest}")


@contextlib.contextmanager
def lock(path):
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def plan(p):
    root, cache = p["root"], p["field_cache"]
    for external in (*[v for k,v in p.items() if k != "root"], PACKAGE):
        if root.is_relative_to(external) or external.is_relative_to(root):
            raise ValueError(f"Use a separate campaign output from {external}")
    root.mkdir(parents=True, exist_ok=True)
    search = PACKAGE / "sweep_models"
    code = [*(p for p in search.rglob("*.py") if not p.name.startswith("test_")),
            *PACKAGE.glob("late_*.py"), CAMPAIGN / "campaign.py",
            CAMPAIGN / "report.py", CAMPAIGN / "candidate_entry.py", CAMPAIGN / "submit_search.sh",
            HERE / "entry.py", HERE / "workflow.py", HERE / "worker.pbs"]
    if not (search / "search.py").is_file():
        raise ValueError("Model search entry point missing from this checkout")
    common = {"box_len":256, "dimension":128, "highres_dimension":384, "threads":32,
              "redshifts":archive.REDSHIFTS, "diagnosed_seed_grid":archive.COARSE,
              "parent_protocol":digest(p["parent"] / "evaluation/protocol.json"),
              "v2_release":digest(p["v2"] / "SHA256SUMS"),
              "series_release":digest(p["series"] / "SHA256SUMS")}
    spec = dict(common, splits={k:list(v) for k,v in SPLITS.items()},
                directories={k:str(v) for k,v in p.items()}, experiment="neutral-emulator-search-v1",
                model_blas_threads=4,
                code={str(f.relative_to(PACKAGE)):digest(f) for f in sorted(code)})
    path = root / "protocol.json"
    if path.exists():
        # The original choices remain fixed if a previous campaign finishes new fields later.
        directories = read(path)["field_directories"]
    else:
        prior = read(cache / "protocol.json") if (cache / "protocol.json").is_file() else {}
        compatible = all(prior.get(k) == v for k,v in common.items())
        directories = {}
        for split, seeds in SPLITS.items():
            for seed in seeds:
                previous = cache / f"seed{seed}"
                if split == "regression":
                    d = p["regression"]
                elif (split in ("train","validation") and compatible and
                      seed in prior.get("splits", {}).get(split, []) and (previous / "completed.json").is_file()):
                    d = previous
                else:
                    d = root / f"seed{seed}"
                directories[str(seed)] = str(d)
    spec["field_directories"] = directories
    freeze(path, spec)
    return spec


def generate(spec, p, seed):
    from series_teacher import generate as generate_coeval
    from run_series import run_epoch

    if seed not in set(SPLITS["train"] + SPLITS["validation"] + SPLITS["blind"]):
        raise ValueError("Unexpected generation seed")
    directory = Path(spec["field_directories"][str(seed)])
    if directory != p["root"] / f"seed{seed}":
        raise ValueError("Refusing to write inside the external field cache")
    rows = generate_coeval(p["parent"], directory / "simulation", seeds=[seed], redshifts=archive.REDSHIFTS,
                           dimension=128, highres_dimension=384, threads=32)
    rows = sorted(rows, key=lambda r:-r["redshift"])
    initials = {r["initial_conditions_sha256"] for r in rows}
    if (len(initials) != 1 or [r["redshift"] for r in rows] != archive.REDSHIFTS or
            any(r["seed"] != seed or r["dimension"] != 128 for r in rows)):
        raise ValueError("Incomplete or unpaired field generation")
    records = []
    for row in rows:
        z = row["redshift"]
        records.append(run_epoch(row, directory / "epochs" / f"z{z:.12g}", p["v2"], seed, z, 128))
    freeze(directory / "epoch_index.json", records)
    freeze(directory / "completed.json", {"seed":seed, "complete":True, "output_HII_DIM":128,
           "initial_conditions_sha256":initials.pop(), "epoch_index_sha256":digest(directory/"epoch_index.json")})


def index(spec, root):
    rows, hashes = [], set()
    for split, seeds in SPLITS.items():
        grid = archive.COARSE if split == "regression" else archive.REDSHIFTS
        for seed in seeds:
            directory = Path(spec["field_directories"][str(seed)])
            stored = list(archive.indexed_records(directory, split, seed, grid))
            # Indexing verifies file digests. The trainer only opens training cubes.
            ic = stored[0]["initial_conditions_sha256"]
            if ic in hashes:
                raise ValueError("Different seeds share initial conditions")
            hashes.add(ic)
            rows.extend(stored)
    freeze(root / "manifest.json", {"box_len":256., "dimension":128, "records":rows,
           "protocol_sha256":digest(root/"protocol.json")})


def files_match(root, file_hashes):
    for filename, expected in file_hashes.items():
        if digest(root / filename) != expected:
            raise ValueError(f"Frozen file changed: {filename}")


def checksums(root, names):
    return {f:digest(root/f) for f in names}


def fit(root, spec):
    receipt = root / "incumbent.sha256.json"
    if receipt.exists():
        files_match(root, read(receipt))
        return
    index(spec, root)
    subprocess.run([sys.executable, str(CAMPAIGN / "candidate_entry.py"), "fit",
                    "--manifest", str(root / "manifest.json"), "--model", str(root / "incumbent.json")],
                    check=True)
    freeze(receipt, checksums(root, ["protocol.json", "manifest.json", "incumbent.json"]))


def selection_receipt(root):
    receipt = read(root / "selection.receipt.json")
    files_match(root, receipt["sha256"])
    choice = read(root / "search" / "selection.json")
    if choice["suitable"] is not receipt["suitable"]:
        raise ValueError("Selection state changed")
    return choice


def select(root):
    if (root / "selection.receipt.json").is_file():
        return selection_receipt(root)["suitable"]
    files_match(root, read(root / "incumbent.sha256.json"))
    search_dir = root / "search"
    rc = subprocess.run([sys.executable, str(HERE / "entry.py"), "select", "--manifest",
            str(root / "manifest.json"), "--incumbent", str(root / "incumbent.json"),
            "--output", str(search_dir)]).returncode
    if rc not in (0, 2):
        raise RuntimeError(f"Candidate search exited with code {rc}")
    choice = read(search_dir / "selection.json")
    protocol_path = search_dir / "protocol.json"
    protocol = read(protocol_path)
    if (type(choice["suitable"]) is not bool or choice["suitable"] != (rc == 0) or
            choice["protocol_sha256"] != digest(protocol_path) or
            choice["manifest_sha256"] != digest(root/"manifest.json") or
            protocol["incumbent_sha256"] != digest(root/"incumbent.json") or
            protocol["manifest_sha256"] != choice["manifest_sha256"]):
        raise ValueError("Selection result disagrees with search inputs or exit status")
    bind = ["protocol.json", "manifest.json", "incumbent.json", "search/protocol.json", "search/selection.json"]
    if choice["suitable"]:
        winner = search_dir / "winner.json"
        validation = search_dir / "validation.json"
        report = read(validation)
        if (report["split"] != "validation" or not report["passed"] or
                choice["model_sha256"] != digest(winner) or choice["winner"] != read(winner)["name"] or
                report["used_for_model_selection"] is not True or report["model_sha256"] != digest(winner) or
                report["manifest_sha256"] != digest(root / "manifest.json")):
            raise ValueError("The winner and its validation set disagree")
        link_frozen(winner, root / "candidate.json")
        link_frozen(validation, root / "reports/validation.json")
        bind.extend(["search/winner.json", "search/validation.json", "candidate.json", "reports/validation.json"])
    freeze(root / "selection.receipt.json", {"suitable":choice["suitable"],"sha256":checksums(root, bind)})
    return choice["suitable"]


def score(root, split):
    if split not in ("regression", "blind"):
        raise ValueError("Expected a post-selection evaluation split")
    if not selection_receipt(root)["suitable"]:
        print(f"Skipped {split}: validation selected no eligible candidate.", flush=True)
        return True
    result = root / "reports" / (split + ".json")
    seal = result.with_suffix(".sha256.json")
    if seal.exists():
        files_match(root, read(seal))
        return read(result)["passed"]
    rc = subprocess.run([sys.executable, str(HERE/"entry.py"), "evaluate", "--manifest",
            str(root/"manifest.json"), "--model", str(root/"candidate.json"),
            "--split", split, "--output", str(result)]).returncode
    if rc not in (0, 2):
        raise RuntimeError(f"{split} exited with code {rc}")
    measured = read(result)
    if (measured["split"] != split or measured["passed"] is not (rc == 0) or
            measured["used_for_model_selection"] is not False or
            measured["model_sha256"] != digest(root/"candidate.json")):
        raise ValueError("Evaluation mismatches the selection or process exit status")
    freeze(seal, checksums(root, [str(result.relative_to(root)), "selection.receipt.json"]))
    return measured["passed"]


def decision(root):
    try:
        chosen = selection_receipt(root)
        if not chosen["suitable"]:
            summary = {"complete":False, "passed":False, "selection_complete":True,
                       "status":"no_eligible_candidate", "held_out_scored":False}
        else:
            for split in ("blind","regression"):
                path = root / "reports" / (split + ".sha256.json")
                if (root / "reports" / (split + ".json")).exists():
                    files_match(root, read(path))
            summary = assessment.summarize(root)
            summary["selection_complete"] = True
        summary["selection_sha256"] = digest(root / "search/selection.json")
        summary["validation_selected_winner"] = chosen.get("winner")
    except (FileNotFoundError, ValueError, KeyError, TypeError) as error:
        summary = {"complete":False, "passed":False, "error":str(error)}
    atomic_json(root/"reports/decision.json", summary)
    return summary["passed"]


def qsub(root, stage, stamp, seed=0, dependencies=()):
    name = f"{stage}_{seed}" if seed else stage
    journal = root / "jobs" / (name + ".id")
    if journal.is_file():
        job = journal.read_text().strip()
        status = subprocess.run(["qstat","-f",job], capture_output=True, text=True)
        if not status.returncode and re.search(r"job_state\s*=\s*[QHRWSTBE]",status.stdout):
            return job
        if status.returncode and "unknown job id" not in (status.stderr+status.stdout).lower():
            raise RuntimeError(f"Could not verify job {job}: {status.stderr}")
    cmd = ["qsub", "-v", ",".join(VARIABLES), "-o", str(root/"logs"/f"{name}_{stamp}.out"),
           "-e", str(root/"logs"/f"{name}_{stamp}.err")]
    if dependencies:
        cmd.extend(["-W", "depend=afterany:" + ":".join(dependencies)])
    env = dict(os.environ, PC_LATE_STAGE=stage, PC_LATE_SEED=str(seed))
    out = subprocess.run([*cmd,str(HERE/"worker.pbs")], env=env, capture_output=True, text=True, check=True)
    job = out.stdout.strip()
    if not re.fullmatch(r"[0-9]+(?:\.[A-Za-z0-9._-]+)?",job):
        raise RuntimeError(f"Unexpected PBS identifier: {job!r}")
    tmp = journal.with_suffix(".tmp")
    tmp.write_text(job+"\n")
    os.replace(tmp, journal)
    print(f"{name}: {job}", flush=True)
    return job


def submit(root, spec):
    for name in ("jobs", "logs", "reports"):
        (root/name).mkdir(exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S") + f"_{os.getpid()}"
    active = []
    for split in ("train", "validation", "blind"):
        for seed in SPLITS[split]:
            where = Path(spec["field_directories"][str(seed)])
            if not (where/"completed.json").exists():
                active.append(qsub(root, "generate", stamp, seed))
    f = qsub(root, "fit", stamp, dependencies=active)
    v = qsub(root, "select", stamp, dependencies=[f])
    assessments = [qsub(root, s, stamp, dependencies=[v]) for s in ("blind","regression")]
    qsub(root, "decision", stamp, dependencies=assessments)
    print(f"Overall result: {root}/reports/decision.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--seed", type=int, default=0)
    a = parser.parse_args()
    p = paths()
    root = p["root"]
    root.mkdir(parents=True, exist_ok=True)
    with lock(root / f"{a.stage}_{a.seed}.lock"):
        spec = plan(p)
        if a.stage == "submit":
            submit(root, spec)
        elif a.stage == "generate":
            generate(spec, p, a.seed)
        elif a.stage == "fit":
            fit(root, spec)
        elif a.stage == "select":
            return 0 if select(root) else 2
        elif a.stage == "decision":
            return 0 if decision(root) else 2
        else:
            return 0 if score(root, a.stage) else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
