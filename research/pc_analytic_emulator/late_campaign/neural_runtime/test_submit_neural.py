"""Exercise the existing-campaign PBS repair, with qsub and qstat simulated."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

RUNTIME = Path(__file__).resolve().parent
PACKAGE = Path("research/pc_analytic_emulator")
CAMPAIGN = PACKAGE / "late_campaign"
ORIGINAL = "74f53e3c6f2017d2ddeb80d6959fbd474659e820"


class SubmitRepair(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        repo, root, parent, series = [base/k for k in ("repo", "run", "physics", "series")]
        worker = repo / CAMPAIGN / "neural_runtime/worker.pbs"
        submit = worker.parents[1] / "submit_neural.sh"
        worker.parent.mkdir(parents=True)
        shutil.copyfile(RUNTIME / "worker.pbs", worker)
        shutil.copyfile(RUNTIME.parent / submit.name, submit)
        code = worker.parent / "gadi.py"
        code.write_text("raise SystemExit(77)\n")
        (repo / PACKAGE / "solver.py").write_text("PHOTONS = 1\n")
        (worker.parent / "test_submit_neural.py").write_text("# previous regression test\n")
        subprocess.run(["git", "init", "-q", str(repo)], check=True)

        def git(*args):
            cmd = ["git", "-c", "user.name=test", "-c", "user.email=test@example.test", *args]
            return subprocess.check_output(cmd, cwd=repo, text=True).strip()

        git("add", ".")
        git("commit", "-qm", "Original")
        old = git("rev-parse", "HEAD")
        (parent / "evaluation").mkdir(parents=True)
        (parent / "evaluation/protocol.json").write_text("{}\n")
        series.mkdir()
        env = dict(os.environ, PC_NEURAL_ROOT=str(root), PC_LATE_PARENT=str(parent),
                   PC_LATE_SERIES=str(series), SIMULATED_QUEUE=str(base))
        for k in ("PC_CORE_ROOT", "PC_CORRECTION_ROOT", "PC_ISLAND_ROOT", "PC_ISLAND_CACHE"):
            env[k] = str(base/k)
        for name in ("runtime.env", "python_path.txt", "compiler_path.txt", "native_source_path.txt"):
            (parent / name).write_text("unused\n")

        def checksum(folder, name, path):
            (folder/name).write_text(f"{hashlib.sha256((folder/path).read_bytes()).hexdigest()}  {path}\n")

        for name in ("prepared", "source", "bundle", "native_source", "native_binary", "python", "compiler"):
            checksum(parent, name+".sha256", "runtime.env")
        (series / "input").write_text("frozen\n")
        checksum(series, "SHA256SUMS", "input")
        for prog, script in {
            "qsub": """#!/bin/bash
set -eu
db=$SIMULATED_QUEUE
id=$(($(wc -l < "$db/ids")+100))
echo "$id.test" >> "$db/ids"
echo "$PC_NEURAL_STAGE $PC_NEURAL_SEED $PC_NEURAL_CODE $*" > "$db/$id.args"
echo Q > "$db/$id.state"
echo "$id.test"
""", "qstat": """#!/bin/bash
id=${2%.test}
state=$(cat "$SIMULATED_QUEUE/$id.state") || exit 2
case "$state" in
    expired) echo "qstat: $2 Job has finished, use -x or -H to obtain historical job information" >&2; exit 1 ;;
    offline) echo "qstat: cannot connect to server" >&2; exit 1 ;;
    *) echo "job_state = $state" ;;
esac
"""}.items():
            (base / prog).write_text(script)
            (base / prog).chmod(0o755)
        (base/"ids").touch()
        env["PATH"] = str(base) + os.pathsep + env["PATH"]

        def launch(check=True):
            return subprocess.run(["bash", str(submit)], env=env, text=True, capture_output=True, check=check)

        self.base, self.root, self.parent, self.repo = base, root, parent, repo
        self.submit, self.code, self.old = submit, code, old
        self.git, self.launch, self.checksum, self.env = git, launch, checksum, env

    def test_failed_wave_reuses_checkpoints_and_waits_for_old_jobs(self):
        base, root, parent = self.base, self.root, self.parent
        submit, code, old = self.submit, self.code, self.old
        git, launch, checksum, env = self.git, self.launch, self.checksum, self.env
        launch()
        jobs = root / "jobs"
        self.assertEqual(len((base/"ids").read_text().splitlines()), 7)
        # The original release recorded ids but had no per-id release tag.
        for marker in jobs.glob("*.release"):
            marker.unlink()
        for i in range(100, 107):
            (base/f"{i}.state").write_text("F")
        (base/"103.state").write_text("R")
        (base/"106.state").write_text("Q")
        (root/"inputs/seed77011/simulation").mkdir(parents=True)
        snapshot = root/"inputs/seed77011/simulation/COMPLETED"
        snapshot.write_text("existing published teacher checkpoint\n")
        checkpoint_identity = (snapshot.stat().st_ino, snapshot.stat().st_mtime_ns)
        (jobs/"already_verified").write_text("pass\n")
        checksum(root, "jobs/prepare_77013.sha256", "jobs/already_verified")

        submit.write_text(submit.read_text().replace(ORIGINAL, old))
        code.write_text("# revised audit\nraise SystemExit(88)\n")
        git("add", ".")
        git("commit", "-qm", "Repair")
        launch()
        repaired = root/"code-audit-repair"
        self.assertEqual((root/"code/commit.txt").read_text().strip(), old)
        self.assertEqual((repaired/"commit.txt").read_text().strip(), git("rev-parse","HEAD"))
        self.assertEqual(checkpoint_identity, (snapshot.stat().st_ino, snapshot.stat().st_mtime_ns))
        self.assertEqual(len((base/"ids").read_text().splitlines()), 13)
        self.assertIn("depend=afterany:103.test:106.test", (base/"107.args").read_text())
        self.assertIn("depend=afterok:107.test:108.test:109.test:110.test:111.test,afterany:106.test",
                      (base/"112.args").read_text())
        launch()
        self.assertEqual(len((base/"ids").read_text().splitlines()), 13)

        # If old work finishes in the meantime, a repair worker uses the seal.
        checksum(root, "jobs/prepare_77021.sha256", "jobs/already_verified")
        run_worker = dict(env, PC_NEURAL_CODE=str(repaired), PC_NEURAL_STAGE="prepare",
                          PC_NEURAL_SEED="77021", PBS_JOBID="109.test", PBS_NCPUS="32")
        result = subprocess.run(["bash", str(repaired/CAMPAIGN/"neural_runtime/worker.pbs")],
                                env=run_worker, check=True, text=True, capture_output=True)
        self.assertIn("Reuse verified prepare_77021", result.stdout)

        # A held afterok analysis tied to a failed prep cannot block its retry.
        (base/"107.state").write_text("F")
        (base/"112.state").write_text("H")
        launch()
        self.assertNotIn("112.test", (base/"113.args").read_text())
        self.assertIn("depend=afterok:113.test:", (base/"114.args").read_text())
        (parent / "evaluation/protocol.json").write_text('{"changed":true}\n')
        self.assertIn("Frozen physics inputs differ", launch(check=False).stderr)

    def test_resume_from_direct_audit_release(self):
        self.check_archived_release_resume("code")

    def test_resume_from_staged_audit_repair(self):
        self.check_archived_release_resume("code-audit-repair")

    def check_archived_release_resume(self, layout):
        self.launch()
        jobs = self.root / "jobs"
        job_list = self.base / "ids"
        first_job = self.base / "100.state"
        if layout == "code-audit-repair":
            # A failed scheduler query occurs after the repair archive is published.
            self.submit.write_text(self.submit.read_text().replace(ORIGINAL, self.old))
            self.code.write_text("# repair the teacher audit\n")
            self.git("commit", "-qam", "Teacher audit repair")
            first_job.write_text("offline")
            self.assertIn("cannot connect", self.launch(check=False).stderr)

        archive = self.root / layout
        frozen = {name: (archive / name).read_bytes()
                  for name in ("commit.txt", "sources.sha256", "inputs.txt", "teacher_protocol.sha256")}
        checkpoint = self.root / "inputs/seed77011/simulation/COMPLETED"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_text("teacher checkpoint\n")
        verified = self.root / "inputs/seed77012/records.json"
        verified.parent.mkdir(parents=True)
        verified.write_text("[]\n")
        self.checksum(self.root, "jobs/prepare_77012.sha256", str(verified.relative_to(self.root)))

        # Only the launcher and its regression test have changed in the next checkout.
        with self.submit.open("a") as script:
            script.write("# launcher update\n")
        (self.code.parent / "test_submit_neural.py").write_text("# new regression coverage\n")
        (self.code.parent / "sampling_worker.pbs").write_text("# separate sampling campaign\n")
        self.git("add", ".")
        self.git("commit", "-qam", "Launcher-only update")
        for state in self.base.glob("*.state"):
            state.write_text("expired")

        # A real scheduler error from a later query still blocks all new submissions.
        (self.base / "105.state").write_text("offline")
        failure = self.launch(check=False)
        self.assertNotEqual(failure.returncode, 0)
        self.assertIn("cannot connect to server", failure.stderr)
        self.assertEqual(len(job_list.read_text().splitlines()), 7)
        (self.base / "105.state").write_text("expired")

        # Catch changed worker bytes even when both release manifests still agree.
        solver = archive / PACKAGE / "solver.py"
        original = solver.read_bytes()
        solver.write_bytes(b"PHOTONS = 2\n")
        self.assertNotEqual(self.launch(check=False).returncode, 0)
        self.assertEqual(len(job_list.read_text().splitlines()), 7)
        solver.write_bytes(original)

        self.launch()
        self.assertEqual(len(job_list.read_text().splitlines()), 13)
        self.assertIn("prepare 77011 " + str(archive), (self.base / "107.args").read_text())
        self.assertEqual((jobs / "prepare_77012.id").read_text().strip(), "101.test")
        analysis = (self.base / "112.args").read_text()
        self.assertIn("depend=afterok:107.test:108.test:109.test:110.test:111.test", analysis)
        self.assertEqual(checkpoint.read_text(), "teacher checkpoint\n")
        for name, original in frozen.items():
            self.assertEqual((archive / name).read_bytes(), original)
        self.launch()
        self.assertEqual(len(job_list.read_text().splitlines()), 13)


if __name__ == "__main__":
    unittest.main()
