"""Mock qsub, modules and physical solvers, execute the real equal-grid worker."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from .test_c2ray_matched_gadi import _commit

HERE = Path(__file__).parent
LAUNCH = "run_c2ray_equal_gadi.sh"
WORKER = "c2ray_equal_gadi.pbs"


@pytest.fixture
def setup(tmp_path):
    repo = tmp_path / "native reference"
    code = repo / "research/pc_transfer_emulator/photon_accounting"
    code.mkdir(parents=True)
    for script in (LAUNCH, WORKER):
        (code / script).write_text((HERE / script).read_text())
    constants = repo / "src/py21cmfast/src/Constants.c"
    constants.parent.mkdir(parents=True)
    constants.touch()
    common = """import sys,os
from pathlib import Path
args=dict(zip(sys.argv[1::2],sys.argv[2::2], strict=True))
assert Path("src/py21cmfast/src/Constants.c").exists()
"""
    (code / "c2ray_equal_es.py").write_text(
        common
        + """
assert os.environ["OMP_THREAD_LIMIT"]=="1"
assert os.environ["PYTHONPATH"].endswith(":native")
assert args["--dimension"]=="24"
assert args["--workers"]=="8"
es=Path(args["--output"])
es.mkdir()
(es/"manifest.json").touch()
"""
    )
    (code / "c2ray_equal.py").write_text(
        common
        + """
assert "NATIVE_ONLY" not in os.environ
assert os.environ["PYTHONPATH"]==os.getcwd()
assert Path(args["--es"],"manifest.json").exists()
rt=Path(args["--rt"])
if "--upstream" in args:
    assert "OMP_THREAD_LIMIT" not in os.environ
    assert os.environ["MPIFC"]=="mpifort"
    assert Path(args["--upstream"],"tables").is_dir()
    rt.mkdir()
    for arm in ("falling","rising"):
        (rt/arm).mkdir()
        (rt/arm/"native_output.bin").touch()
    (rt/"summary.json").touch()
else:
    assert (rt/"summary.json").exists()
    assert os.environ["MPLBACKEND"]=="Agg"
    assert "MPIFC" not in os.environ
    out=Path(args["--output"])
    out.mkdir()
    (out/"comparison.pdf").write_text(os.environ["PC_C2RAY_REVISION"])
"""
    )
    sha = _commit(repo)
    upstream = tmp_path / "upstream"
    (upstream / "code").mkdir(parents=True)
    (upstream / "tables").mkdir()
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "runtime.env").write_text(
        "export NATIVE_ONLY=1\nPC_MODULES=(my_modules)\n"
    )
    (parent / "python_path.txt").write_text(sys.executable)
    (parent / "compiler_path.txt").write_text("compiler")
    (parent / "native_source_path.txt").write_text("native")
    for script, body in {
        "qsub": 'echo "$@" >> "$C2_EQUAL_ROOT/calls"\necho 123.gadi-pbs\nexit "${QSUB_RC:-0}"',
        "module": 'echo "$@" >> "$PC_C2_EQUAL_RUN/modules"',
    }.items():
        exe = tmp_path / script
        exe.write_text("#!/bin/bash\n" + body + "\n")
        exe.chmod(0o755)
    env = dict(
        os.environ,
        USER="test",
        PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
        C2_EQUAL_ROOT=str(tmp_path / "jobs"),
        PC_LATE_PARENT=str(parent),
        C2_UPSTREAM_REPO=str(upstream),
        OMP_THREAD_LIMIT="1",
        PBS_JOBID="123.gadi-pbs",
        PBS_JOBFS=str(tmp_path),
        PBS_NCPUS="32",
    )
    env.pop("MPIFC", None)
    return ["bash", code / LAUNCH], env, Path(env["C2_EQUAL_ROOT"]), sha


def test_one_job_and_plot_only(setup):
    cmd, env, root, sha = setup
    subprocess.run([*cmd, "submit"], env=env, check=True)
    (run,) = root.glob("*_submit_*")
    (call,) = (root / "calls").read_text().splitlines()
    assert "-m n -v PC_C2_EQUAL_RUN -N c2eq24" in call and "depend" not in call
    assert (run / "job_id.txt").read_text().strip() == "123.gadi-pbs"
    assert not (run / "es").exists()
    worker = ["bash", run / "job.pbs"]
    job_env = env | {"PC_C2_EQUAL_RUN": str(run)}
    target = cmd[1].with_name("c2ray_equal_es.py")
    before = target.read_text()
    target.write_text("raise SystemExit(5)")
    subprocess.run(worker, env=job_env, check=True)
    assert subprocess.run(worker, env=job_env, check=False).returncode != 0
    target.write_text(before)
    assert (run / "results/comparison.pdf").read_text() == sha
    subprocess.run([*cmd, "plot", run], env=env, check=True)
    (plot,) = root.glob("*_plot_*")
    subprocess.run(
        ["bash", plot / "job.pbs"],
        env=env | {"PC_C2_EQUAL_RUN": str(plot), "PBS_NCPUS": "4"},
        check=True,
    )
    assert (plot / "results/comparison.pdf").read_text() == sha
    assert not (plot / "es").exists() and not (plot / "rt").exists()


def test_preflight_and_no_retry(setup):
    cmd, env, root, _ = setup
    for args in (["submit", "128"], ["plot", root], ["submit", "24", "again"]):
        assert subprocess.run([*cmd, *args], env=env, check=False).returncode != 0
    assert not root.exists()
    assert (
        subprocess.run(
            [*cmd, "submit"], env=env | {"QSUB_RC": "31"}, check=False
        ).returncode
        == 31
    )
    assert len((root / "calls").read_text().splitlines()) == 1
