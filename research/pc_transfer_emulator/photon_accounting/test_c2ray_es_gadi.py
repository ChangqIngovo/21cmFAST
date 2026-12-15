"""Run the actual launcher and pinned worker with fake qsub and fake solvers."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from .test_c2ray_matched_gadi import _commit

HERE = Path(__file__).parent
LAUNCH = "run_c2ray_es_gadi.sh"
WORKER = "c2ray_es_gadi.pbs"


@pytest.fixture
def control(tmp_path):
    repo = tmp_path / "repo dir"
    code = repo / "research/pc_transfer_emulator/photon_accounting"
    code.mkdir(parents=True)
    for script in (LAUNCH, WORKER):
        (code / script).write_text((HERE / script).read_text())
    constant = repo / "src/py21cmfast/src/Constants.c"
    constant.parent.mkdir(parents=True)
    constant.touch()
    common = """import json, os, sys
from pathlib import Path
assert Path("src/py21cmfast/src/Constants.c").is_file()
assert os.environ["OMP_NUM_THREADS"] == "1"
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
out = Path(args["--output"])
out.mkdir()
"""
    (code / "c2ray_es_replay.py").write_text(
        common
        + """
assert os.environ["PYTHONPATH"].endswith(":native")
assert os.environ["CXX"] == "compiler"
assert args["--workers"] == "12"
assert Path(args["--matched"]).name == "test archive"
(out / "manifest.json").write_text(json.dumps({"complete": True}))
"""
    )
    (code / "c2ray_es_compare.py").write_text(
        common
        + """
assert os.environ["PYTHONPATH"] == os.getcwd()
assert os.environ["MPLBACKEND"] == "Agg"
assert "NATIVE_ONLY" not in os.environ
assert Path(os.environ["MPLCONFIGDIR"]).is_dir()
assert Path(args["--es"], "manifest.json").is_file()
args["revision"] = os.environ["PC_C2RAY_REVISION"]
(out / "args").write_text(json.dumps(args))
"""
    )
    revision = _commit(repo)
    pilot = tmp_path / "pilot results"
    pilot.mkdir()
    matched = tmp_path / "matched/test archive"
    (pilot / "summary.json").write_text(
        json.dumps({"complete": True, "ledger_passed": False, "epochs": 48})
    )
    (pilot / "pair.json").write_text(
        json.dumps(
            {
                "seed": 107031,
                "source_dimension": 128,
                "rt_dimension": 16,
                "mode": "matched",
                "box_len": 256,
                "matched": str(matched),
            }
        )
    )
    for arm in ("falling", "rising"):
        source = pilot / "inputs" / arm
        source.mkdir(parents=True)
        for name in ("input.bin", "input_manifest.json", "source.npz"):
            (source / name).touch()
        (pilot / arm).mkdir()
        for name in ("summary.json", "native_output.bin", "xHI.npz", "transport.json"):
            (pilot / arm / name).touch()
        for z in ("z20", "z3"):
            folder = matched / "native" / f"fid_{arm}" / "seed107031" / z
            folder.mkdir(parents=True)
            for name in ("match.json", "native.npz", "stock_receipt.json"):
                (folder / name).touch()
    parent = tmp_path / "runtime"
    parent.mkdir()
    (matched.parent / "campaign.json").write_text(json.dumps({"parent": str(parent)}))
    (parent / "runtime.env").write_text("PC_MODULES=(native)\nexport NATIVE_ONLY=1\n")
    (parent / "python_path.txt").write_text(sys.executable + "\n")
    (parent / "compiler_path.txt").write_text("compiler\n")
    (parent / "native_source_path.txt").write_text("native\n")
    for name, body in {
        "qsub": 'echo "$@" >> "$C2_ES_ROOT/calls"\necho 99.gadi-pbs\nexit "${RC:-0}"',
        "module": 'echo "$@" >> "$PC_C2_ES_RUN/modules"',
    }.items():
        path = tmp_path / name
        path.write_text("#!/bin/bash\n" + body + "\n")
        path.chmod(0o755)
    env = dict(
        os.environ,
        PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
        C2_ES_ROOT=str(tmp_path / "jobs"),
        USER="test",
        RC="0",
    )
    env.pop("PC_LATE_PARENT", None)
    return code, env, pilot, revision


def _worker(run, env, tmp_path, cpus):
    env = env | {
        "PC_C2_ES_RUN": str(run),
        "PBS_NCPUS": str(cpus),
        "PBS_JOBID": "99.gadi-pbs",
        "PBS_JOBFS": str(tmp_path),
    }
    return subprocess.run(["bash", run / "job.pbs"], env=env, check=False).returncode


def test_pinned_fresh_and_replot(control, tmp_path):
    code, env, pilot, revision = control
    launch = ["bash", code / LAUNCH]
    root = Path(env["C2_ES_ROOT"])
    subprocess.run([*launch, "submit", pilot.name], env=env, cwd=tmp_path, check=True)
    (run,) = root.glob(revision[:10] + "_*")
    (call,) = (root / "calls").read_text().splitlines()
    assert call.startswith("-m n -v PC_C2_ES_RUN -o ") and "-W" not in call
    assert (run / "job_id.txt").read_text().strip() == "99.gadi-pbs"
    assert "ncpus=32,mem=128GB" in (run / "job.pbs").read_text()
    replay = code / "c2ray_es_replay.py"
    old = replay.read_text()
    replay.write_text("raise SystemExit(7)")
    assert _worker(run, env, tmp_path, 32) == 0
    replay.write_text(old)
    assert _worker(run, env, tmp_path, 32) != 0
    assert (run / "modules").read_text().splitlines() == [
        "--force purge",
        "load native",
        "--force purge",
        "load python3/3.12.1",
    ]
    assert json.loads((run / "results/args").read_text()) == {
        "--pilot": str(pilot),
        "--es": str(run / "es"),
        "--output": str(run / "results"),
        "revision": revision,
    }

    (tmp_path / "runtime/runtime.env").unlink()
    subprocess.run([*launch, "plot", pilot, run / "es"], env=env, check=True)
    (plot,) = set(root.glob(revision[:10] + "_*")) - {run}
    assert _worker(plot, env, tmp_path, 4) == 0
    assert not (plot / "es").exists()
    assert json.loads((plot / "results/args").read_text())["--es"] == str(run / "es")
    assert "load native" not in (plot / "modules").read_text()
    assert "-N c2esplot -l ncpus=4" in (root / "calls").read_text()


def test_preflight(control, tmp_path):
    code, env, pilot, _ = control
    cmd = ["bash", code / LAUNCH]
    es = tmp_path / "partial"
    es.mkdir()
    (es / "manifest.json").write_text('{"complete": false}')
    for args in ([], ["submit"], ["plot", pilot, es], ["submit", pilot, es]):
        assert subprocess.run([*cmd, *args], env=env, check=False).returncode
    for missing in (
        tmp_path / "runtime/runtime.env",
        pilot / "rising/native_output.bin",
        pilot / "falling/transport.json",
    ):
        data = missing.read_bytes()
        missing.unlink()
        assert subprocess.run([*cmd, "submit", pilot], env=env, check=False).returncode
        missing.write_bytes(data)
    (pilot / "summary.json").write_text('{"complete": false, "epochs": 48}')
    assert subprocess.run([*cmd, "submit", pilot], env=env, check=False).returncode
    assert not Path(env["C2_ES_ROOT"]).exists()


def test_no_retry(control):
    code, env, pilot, _ = control
    cmd = ["bash", code / LAUNCH, "submit", pilot]
    assert subprocess.run(cmd, env=env | {"RC": "9"}, check=False).returncode == 9
    (code / WORKER).write_text("dirty")
    assert subprocess.run(cmd, env=env, check=False).returncode == 2
    assert len((Path(env["C2_ES_ROOT"]) / "calls").read_text().splitlines()) == 1
