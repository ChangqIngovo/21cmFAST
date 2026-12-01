"""Exercise a full sampling submission and retry against a fake PBS queue."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

RUNTIME = Path(__file__).resolve().parent
PACKAGE = Path("research/pc_analytic_emulator/late_campaign")


class SamplingSubmit(unittest.TestCase):
    def test_submit_resume_and_verify_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            repo, baseline, root = (folder / n for n in ("repo", "baseline", "sample"))
            campaign = repo / PACKAGE
            (campaign / "neural_runtime").mkdir(parents=True)
            submit = campaign / "submit_sampling.sh"
            shutil.copyfile(RUNTIME.parent / submit.name, submit)
            shutil.copyfile(RUNTIME/"sampling_worker.pbs", campaign/"neural_runtime/sampling_worker.pbs")
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@test",
                            "commit", "-qm", "fixture"], cwd=repo, check=True)
            (baseline / "jobs").mkdir(parents=True)
            (baseline / "code").mkdir()
            paths = [folder / k for k in ("parent", "series", "cache", "islands", "core", "correction")]
            for path in paths:
                path.mkdir()
            signature = b"frozen inputs\n"
            signature_path = paths[0] / "physics.json"
            signature_path.write_bytes(signature)
            digest = hashlib.sha256(signature).hexdigest()
            (baseline/"code/inputs.txt").write_text("\n".join(map(str, paths)) + f"\n{digest}  {signature_path}\n")
            (baseline/"artifact.json").write_bytes(signature)
            for stage in ("prepare_77011", "prepare_77012", "prepare_77013", "prepare_88231", "evaluate_0"):
                (baseline/"jobs"/(stage+".sha256")).write_text(f"{digest}  artifact.json\n")
            (folder/"qsub").write_text("""#!/bin/bash
set -eu
n=$(($(wc -l < "$DB/log")+100))
echo "$PC_SAMPLING_STEP $*" >> "$DB/log"
echo Q > "$DB/$n"
echo "$n.gadi-pbs"
""")
            (folder/"qstat").write_text("""#!/bin/bash
state=$(cat "$DB/${2%%.*}") || exit 2
case $state in
    finished) echo "qstat: $2 Job has finished, use -x or -H to obtain historical job information" >&2; exit 1 ;;
    offline) echo "cannot connect to server" >&2; exit 1 ;;
    *) echo "job_state = $state" ;;
esac
""")
            for name in ("qsub", "qstat"):
                (folder/name).chmod(0o755)
            (folder/"log").touch()
            env = dict(os.environ, PC_NEURAL_ROOT=str(baseline), PC_SAMPLING_ROOT=str(root),
                       PATH=str(folder)+os.pathsep+os.environ["PATH"], DB=str(folder))

            def launch(check=True):
                return subprocess.run(["bash", str(submit)], env=env, check=check, capture_output=True, text=True)

            def log():
                return (folder/"log").read_text().splitlines()

            key = "a" * 64
            original_cache = baseline / "native_exposures" / key
            original_cache.mkdir(parents=True)
            for name in ("fields.npy", "receipt.json"):
                (original_cache / name).write_text("sealed")
            (baseline / "native_exposures" / ("b" * 64)).mkdir()
            launch()
            self.assertEqual((root / "native_exposures" / key).resolve(), original_cache)
            self.assertFalse((root / "native_exposures" / ("b" * 64)).exists())
            lines = log()
            expected = ("fit_3 prepare_77014 prepare_77015 prepare_77016 fit_6 prepare_77017 "
                        "prepare_77018 prepare_77019 prepare_77020 prepare_77022 prepare_77023 fit_12 compare")
            self.assertEqual([line.split()[0] for line in lines], expected.split())
            self.assertIn("-q hugemem -l mem=256GB", lines[4])
            self.assertIn("-q hugemem -l mem=384GB", lines[11])
            for i, line in enumerate(lines[1:]):
                self.assertIn(f"depend=afterany:{i+100}.gadi-pbs", line)
            launch()
            self.assertEqual(log(), lines)

            # A failed prepare was missed by the fits already in the queue. Only
            # that seed and its dependent fits/comparison need replacements.
            (folder/"101").write_text("finished")
            (folder/"112").write_text("offline")
            failure = launch(check=False)
            self.assertNotEqual(failure.returncode, 0)
            self.assertIn("cannot connect", failure.stderr)
            self.assertEqual(log(), lines)
            (folder/"112").write_text("Q")
            launch()
            self.assertEqual([line.split()[0] for line in log()[13:]],
                             ["prepare_77014", "fit_6", "fit_12", "compare"])
            launch()
            self.assertEqual(len(log()), 17)

            # A completed group's artifacts are checked before scheduling any more work.
            (root/"artifact.json").write_bytes(signature)
            seal = root/"jobs/prepare_77022.sha256"
            seal.write_text(f"{digest}  artifact.json\n")
            (folder/"109").write_text("finished")
            launch()
            self.assertEqual(len(log()), 17)
            (root/"artifact.json").write_text("edited")
            self.assertNotEqual(launch(check=False).returncode, 0)
            self.assertEqual(len(log()), 17)
            (root/"artifact.json").write_bytes(signature)
            (baseline/"artifact.json").write_text("changed baseline")
            self.assertNotEqual(launch(check=False).returncode, 0)
            self.assertEqual(len(log()), 17)


if __name__ == "__main__":
    unittest.main()
