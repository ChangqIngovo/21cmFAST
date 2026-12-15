"""Exercise the bounded C²-Ray pilot with isolated repos and a fake PBS command."""

import json
import os
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).parent
PILOT = "run_c2ray_matched_gadi.sh"
WORKER = "c2ray_matched_gadi.pbs"
PIN = "a363656ff1c3b4b4c7334f398578d8c469154515"


def _commit(repo):
    git = ["git", "-C", str(repo)]
    subprocess.run(
        [*git, "init", "-q", "-b", "research/pc-photon-accounting"], check=True
    )
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run(
        [
            *git,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        check=True,
    )
    return subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()


@pytest.fixture
def setup(tmp_path):
    repo = tmp_path / "test repo"
    code = repo / "research/pc_transfer_emulator/photon_accounting"
    code.mkdir(parents=True)
    source = repo / "src/py21cmfast/src/Constants.c"
    source.parent.mkdir(parents=True)
    source.touch()
    (code / WORKER).write_text((HERE / WORKER).read_text())
    (code / "c2ray_matched.py").write_text(
        """import json, os, sys
from pathlib import Path
args = sys.argv[1:]
assert Path('src/py21cmfast/src/Constants.c').is_file()
assert Path(args[args.index('--upstream') + 1], 'code/driver').read_text() == 'pinned'
out = Path(args[args.index('--output') + 1])
out.mkdir()
(out / 'args').write_text(json.dumps([os.environ['PC_C2RAY_REVISION'], *args]))
"""
    )
    (code / "c2ray_original.py").write_text(
        (code / "c2ray_matched.py").read_text() + "(out / 'original').touch()\n"
    )
    (code / "c2ray_catalog_control.py").write_text(
        (code / "c2ray_matched.py").read_text()
        + """pilot = Path(args[args.index('--pilot') + 1])
archive = Path(json.loads((pilot / 'pair.json').read_text())['matched'])
assert (archive / 'native/fid_rising/seed107031/z20/native.npz').is_file()
assert Path('research/c2ray_teacher/catalog_driver.F90').is_file()
(out / 'catalog').write_text(str(archive))
"""
    )
    (code / "c2ray_catalog.py").touch()
    driver = repo / "research/c2ray_teacher/catalog_driver.F90"
    driver.parent.mkdir()
    driver.touch()
    upstream = tmp_path / "upstream"
    (upstream / "code").mkdir(parents=True)
    (upstream / "code/driver").write_text("pinned")
    (upstream / "tables").mkdir()
    matched = tmp_path / "paired inputs"
    for arm in ("falling", "rising"):
        node = matched / f"native/fid_{arm}/seed107031/z20"
        node.mkdir(parents=True)
        for key in ("match.json", "native.npz", "stock_receipt.json"):
            (node / key).touch()
    for name, body in {
        "module": "exit 0",
        "qsub": 'echo "$@" >> "${PC_C2RAY_RUN%/*}/calls"\necho 10.gadi-pbs\nexit "${RC:-0}"',
    }.items():
        path = tmp_path / name
        path.write_text("#!/bin/bash\n" + body + "\n")
        path.chmod(0o755)
    env = dict(
        os.environ,
        PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
        C2_RUN_ROOT=str(tmp_path / "jobs"),
        C2_ORIGINAL_ROOT=str(tmp_path / "controls"),
        C2_CATALOG_ROOT=str(tmp_path / "catalogs"),
        C2_UPSTREAM_REPO=str(upstream),
        PC_ACCOUNTING_MATCHED=str(matched),
        USER="test",
        RC="0",
    )
    return code, env


@pytest.mark.parametrize("using_git", [False, True])
def test_pinned_offline_pilot(setup, tmp_path, using_git):
    code, env = setup
    upstream = Path(env["C2_UPSTREAM_REPO"])
    pin = _commit(upstream) if using_git else PIN
    (code / PILOT).write_text((HERE / PILOT).read_text().replace(PIN, pin))
    revision = _commit(code.parents[2])
    subprocess.run(["bash", code / PILOT, "submit"], env=env, check=True)
    root = Path(env["C2_RUN_ROOT"])
    (run,) = root.glob(revision[:10] + "_*")
    (call,) = (root / "calls").read_text().splitlines()
    assert call.startswith("-m n -v PC_C2RAY_RUN -o ") and "-W" not in call
    script = run / "job.pbs"
    assert "ncpus=32,mem=128GB,jobfs=8GB,walltime=04:00:00" in script.read_text()
    assert (run / "job_id.txt").read_text().strip() == "10.gadi-pbs"
    (code / "c2ray_matched.py").write_text("raise SystemExit(5)")
    if using_git:
        (upstream / "code/driver").write_text("dirty")
    env.update(
        PC_C2RAY_RUN=str(run),
        PBS_JOBID="10.gadi-pbs",
        PBS_NCPUS="32",
        PBS_JOBFS=str(tmp_path),
    )
    subprocess.run(["bash", script], env=env, check=True)
    args = json.loads((run / "results/args").read_text())
    assert args[:3] == [revision, "--matched", env["PC_ACCOUNTING_MATCHED"]]
    assert args[-8:] == [
        "--workers",
        "32",
        "--seed",
        "107031",
        "--dimension",
        "16",
        "--mode",
        "matched",
    ]
    assert subprocess.run(["bash", script], env=env, check=False).returncode != 0


def test_no_blind_retry(setup):
    code, env = setup
    (code / PILOT).write_text((HERE / PILOT).read_text())
    _commit(code.parents[2])
    cmd = ["bash", code / PILOT, "submit"]
    env["RC"] = "7"
    assert subprocess.run(cmd, env=env, check=False).returncode == 7
    (code / WORKER).write_text("dirty")
    assert subprocess.run(cmd, env=env, check=False).returncode == 2
    assert len((Path(env["C2_RUN_ROOT"]) / "calls").read_text().splitlines()) == 1


def test_missing_offline_inputs(setup):
    code, env = setup
    (code / PILOT).write_text((HERE / PILOT).read_text())
    _commit(code.parents[2])
    cmd = ["bash", code / PILOT, "submit"]
    for key in ("C2_UPSTREAM_REPO", "PC_ACCOUNTING_MATCHED"):
        trial = env | {key: env[key] + "_missing"}
        assert subprocess.run(cmd, env=trial, check=False).returncode == 2
    assert not Path(env["C2_RUN_ROOT"]).exists()


def _complete(pilot):
    pilot.mkdir(parents=True)
    (pilot / "summary.json").write_text('{"complete": true}')
    (pilot / "pair.json").touch()
    (pilot / "build").mkdir()
    (pilot / "build/build_manifest.json").touch()
    for arm in ("falling", "rising"):
        (pilot / "inputs" / arm).mkdir(parents=True)
        for name in ("input.bin", "source.npz", "input_manifest.json"):
            (pilot / "inputs" / arm / name).touch()
        (pilot / arm).mkdir()
        for name in ("summary.json", "native_output.bin", "xHI.npz"):
            (pilot / arm / name).touch()


@pytest.mark.parametrize("source", ["fresh", "prior", "current", "explicit"])
def test_original_pins_inputs_and_submits_one_worker(setup, tmp_path, source):
    code, env = setup
    (code / PILOT).write_text((HERE / PILOT).read_text())
    revision = _commit(code.parents[2])
    root = Path(env["C2_RUN_ROOT"])
    out = Path(env["C2_ORIGINAL_ROOT"])
    cmd = ["bash", code / PILOT, "original"]
    if source == "fresh":
        option, path = "--matched", env["PC_ACCOUNTING_MATCHED"]
    else:
        prefix = revision[:10] if source == "current" else "fbe1124c57"
        pilot = root / f"{prefix}_123456/results"
        _complete(pilot)
        option, path = "--pilot", str(pilot)
        env["PC_ACCOUNTING_MATCHED"] = str(tmp_path / "unavailable")
        if source == "explicit":
            # An explicit relative path resolves before the checkout change.
            (root / "fbe1124c57_abcdef").mkdir()
            cmd.append(pilot.relative_to(tmp_path))
    subprocess.run(cmd, env=env, check=True, cwd=tmp_path)
    (call,) = (out / "calls").read_text().splitlines()
    assert call.startswith("-m n -v PC_C2RAY_RUN -N c2orig16 -o ") and "-W" not in call
    (run,) = out.glob(revision[:10] + "_*")
    env.update(
        PC_C2RAY_RUN=str(run),
        PBS_JOBID="10.gadi-pbs",
        PBS_NCPUS="32",
        PBS_JOBFS=str(tmp_path),
    )
    (code / "c2ray_original.py").write_text("raise SystemExit(5)")
    subprocess.run(["bash", run / "job.pbs"], env=env, check=True)
    assert (run / "results/original").is_file()
    assert json.loads((run / "results/args").read_text()) == [
        revision,
        option,
        path,
        "--upstream",
        env["C2_UPSTREAM_REPO"],
        "--output",
        str(run / "results"),
        "--workers",
        "32",
    ]


def test_original_rejects_incomplete_or_ambiguous_pilot(setup):
    code, env = setup
    (code / PILOT).write_text((HERE / PILOT).read_text())
    revision = _commit(code.parents[2])
    cmd = ["bash", code / PILOT, "original"]
    root = Path(env["C2_RUN_ROOT"])
    pilot = root / "fbe1124c57_123456/results"
    pilot.parent.mkdir(parents=True)
    assert subprocess.run(cmd, env=env, check=False).returncode == 2
    _complete(pilot)
    (pilot / "summary.json").write_text('{"complete": false}')
    assert subprocess.run(cmd, env=env, check=False).returncode == 2
    (pilot / "summary.json").write_text('{"complete": true}')
    (pilot / "inputs/rising/input.bin").unlink()
    assert subprocess.run(cmd, env=env, check=False).returncode == 2
    (pilot / "inputs/rising/input.bin").touch()
    _complete(root / f"{revision[:10]}_abcdef/results")
    assert subprocess.run(cmd, env=env, check=False).returncode == 2
    assert (
        subprocess.run([*cmd, root / "missing"], env=env, check=False).returncode == 2
    )
    assert not Path(env["C2_ORIGINAL_ROOT"]).exists()


def test_catalog_requires_explicit_completed_pilot(setup, tmp_path):
    code, env = setup
    (code / PILOT).write_text((HERE / PILOT).read_text())
    _commit(code.parents[2])
    cmd = ["bash", code / PILOT, "catalog"]
    pilot = tmp_path / "completed/results"
    _complete(pilot)
    for invalid in ([], [tmp_path / "absent"], [pilot, pilot]):
        assert subprocess.run([*cmd, *invalid], env=env, check=False).returncode == 2
    (pilot / "summary.json").write_text('{"complete": false}')
    assert subprocess.run([*cmd, pilot], env=env, check=False).returncode == 2
    (pilot / "summary.json").write_text('{"complete": true}')
    (pilot / "rising/native_output.bin").unlink()
    assert subprocess.run([*cmd, pilot], env=env, check=False).returncode == 2
    assert not Path(env["C2_CATALOG_ROOT"]).exists()


def test_catalog_pinned_worker_uses_archived_path(setup, tmp_path):
    code, env = setup
    (code / PILOT).write_text((HERE / PILOT).read_text())
    revision = _commit(code.parents[2])
    pilot = tmp_path / "explicit pilot/results"
    _complete(pilot)
    matched = env["PC_ACCOUNTING_MATCHED"]
    (pilot / "pair.json").write_text(json.dumps({"matched": matched}))
    env["PC_ACCOUNTING_MATCHED"] = str(tmp_path / "wrong")
    subprocess.run(
        ["bash", code / PILOT, "catalog", pilot.relative_to(tmp_path)],
        env=env,
        cwd=tmp_path,
        check=True,
    )
    out = Path(env["C2_CATALOG_ROOT"])
    (call,) = (out / "calls").read_text().splitlines()
    assert call.startswith("-m n -v PC_C2RAY_RUN -N c2cat16 -o ") and "-W" not in call
    (run,) = out.glob(revision[:10] + "_*")
    assert not Path(env["C2_RUN_ROOT"]).exists()
    assert not Path(env["C2_ORIGINAL_ROOT"]).exists()
    env.update(
        PC_C2RAY_RUN=str(run),
        PBS_JOBID="10.gadi-pbs",
        PBS_NCPUS="32",
        PBS_JOBFS=str(tmp_path),
    )
    (code / "c2ray_catalog_control.py").write_text("raise SystemExit(5)")
    subprocess.run(["bash", run / "job.pbs"], env=env, check=True)
    assert (run / "results/catalog").read_text() == matched
    assert json.loads((run / "results/args").read_text()) == [
        revision,
        "--pilot",
        str(pilot),
        "--upstream",
        env["C2_UPSTREAM_REPO"],
        "--output",
        str(run / "results"),
        "--workers",
        "32",
    ]
