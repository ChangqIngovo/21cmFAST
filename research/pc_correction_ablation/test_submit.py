"""Exercise the Gadi launcher and the PBS worker against a small frozen runtime."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
PKG = Path("research/pc_correction_ablation")


def seal(base, receipt, *names):
    path = base / receipt
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{hashlib.sha256((base/name).read_bytes()).hexdigest()}  {name}\n"
                            for name in names))


class AblationJobTests(unittest.TestCase):
    def test_frozen_worker_retry_and_result_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp).resolve()
            root, original, repo, parent, series, bins = (base / name for name in
                ("sampling", "original", "repo", "parent", "series", "bin"))
            for path in (root/"code", original/"code", repo/PKG, parent, series, bins):
                path.mkdir(parents=True)
            (root/"code/baseline.txt").write_text(str(original)+"\n")
            (original/"code/inputs.txt").write_text(
                "\n".join(map(str, (parent, series, base/"island_cache", base/"islands",
                                      base/"core", base/"correction"))) + "\n")
            # Audit a filename recorded as absolute by the original fit launcher.
            (original/"record").write_text("original set\n")
            with (original/"code/inputs.txt").open("a") as stream:
                stream.write(hashlib.sha256((original/"record").read_bytes()).hexdigest()
                             + "  " + str(original/"record") + "\n")
            seal(original, root/"code/baseline.sha256", "code/inputs.txt")
            seal(root/"code", "sources.sha256", "baseline.txt")
            (root/"fits/n12").mkdir(parents=True)
            (root/"fits/n12/model.json").write_text("{}")
            seal(root, "jobs/fit_12.sha256", "fits/n12/model.json")
            (series/"v").write_text("frozen")
            seal(series, "SHA256SUMS", "v")
            (parent/"runtime.env").write_text("module() { :; }\nPC_MODULES=(python3)\n")
            (parent/"python_path.txt").write_text(sys.executable+"\n")
            (parent/"compiler_path.txt").write_text("/usr/bin/c++\n")
            (parent/"native_source_path.txt").write_text(str(parent/"native")+"\n")
            for name in ("prepared","source","bundle","native_source","native_binary","python","compiler"):
                seal(parent, name+".sha256", "runtime.env")
            diagnostic = repo / "research/pc_mass_diagnostic"
            diagnostic.mkdir(parents=True)
            (diagnostic/"run.py").write_text("marker = 'from diagnostic release'\n")
            seal(root, "diagnostics/jobs/teacher_mass_n12.sha256", "jobs/fit_12.sha256")
            for name in ("worker.pbs", "submit.sh"):
                shutil.copyfile(HERE/name, repo/PKG/name)
            (repo/PKG/"run.py").write_text("""
import argparse, os
from pathlib import Path
p = argparse.ArgumentParser()
for key in ("root", "baseline-root", "output"):
    p.add_argument("--" + key, required=True, type=Path)
a = p.parse_args()
assert a.root.resolve() == Path(os.environ["PC_SAMPLING_ROOT"])
assert a.baseline_root == Path((a.root/"code/baseline.txt").read_text().strip())
assert os.environ["PYTHONPATH"].split(":")[0] == str(a.root/"code")
assert os.environ["OMP_NUM_THREADS"] == "32"
from research.pc_mass_diagnostic.run import marker
assert marker == "from diagnostic release"
a.output.mkdir(parents=True)
for name in ("summary.json", "rows.csv", "shells.csv", "outputs.json", "heads.json"):
    (a.output/name).write_text("paired")
""")
            subprocess.run(["git","init","-q",str(repo)],check=True)
            subprocess.run(["git","add","."],cwd=repo,check=True)
            subprocess.run(["git","-c","user.name=test","-c","user.email=t@example.test",
                            "commit","-qm","fixture"],cwd=repo,check=True)
            (bins/"qsub").write_text('#!/bin/sh\necho x >> "$DB/calls"\necho "$PC_ABLATION_CODE" > "$DB/release"\necho 100.gadi\n')
            (bins/"qstat").write_text('#!/bin/sh\nif [ -e "$DB/finished" ]; then echo "Job has finished" >&2; exit 1; fi\necho "    job_state = Q"\n')
            for script in bins.iterdir():
                script.chmod(0o755)
            env = dict(os.environ, PC_SAMPLING_ROOT=str(root), DB=str(base), PATH=str(bins)+":"+os.environ["PATH"])
            def launch(check=True):
                return subprocess.run(["bash",str(repo/PKG/"submit.sh")],env=env,capture_output=True,text=True,check=check)
            self.assertIn("100.gadi", launch().stdout)
            self.assertIn("Active ablation", launch().stdout)
            (base/"finished").touch()
            self.assertIn("Ablation job", launch().stdout)
            release = Path((base/"release").read_text().strip())
            # A user's checkout can change after submission. PBS uses the frozen files.
            (repo/PKG/"run.py").write_text("raise AssertionError('mutable checkout')\n")
            subprocess.run(["bash",str(release/PKG/"worker.pbs")],env=dict(env,
                           PC_ABLATION_CODE=str(release),PBS_JOBID="100.gadi",PBS_NCPUS="32"),check=True)
            self.assertIn("Completed ablation", launch().stdout)
            (root/"diagnostics/correction_ablation_n12/rows.csv").write_text("changed")
            self.assertNotEqual(launch(check=False).returncode, 0)
            self.assertEqual((base/"calls").read_text().splitlines(), ["x","x"])


if __name__ == "__main__":
    unittest.main()
