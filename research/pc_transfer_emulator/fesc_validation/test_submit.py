import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from research.pc_transfer_emulator.fesc_validation import submit


class SubmissionTests(unittest.TestCase):
    def test_retry_and_collect_complete_histories(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            base = Path(tmp)
            root, runs = base / "run", base / "inputs"
            parent = runs / "pc32_L256_64seeds_portable_v1"
            parent.mkdir(parents=True)
            for name in ("runtime.env", "python_path.txt", "compiler_path.txt", "native_source_path.txt"):
                (parent / name).touch()
            model = base / "fit.json"
            model.write_text("{}")
            stack.enter_context(patch.dict(submit.os.environ, {"PC_FESC_MODEL": str(model),
                                                               "PC_LATE_PARENT": str(parent)}))
            stack.enter_context(patch.object(submit, "MODEL_SHA256", hashlib.sha256(model.read_bytes()).hexdigest()))
            stack.enter_context(patch.object(submit, "SCENARIOS", {"fid_flat": {"log10_fesc10": -1.22, "alpha_esc": 0}}))
            stack.enter_context(patch.object(submit, "SEEDS", (101, 102)))
            sha = "e" * 40
            stack.enter_context(patch.object(submit.subprocess, "check_output",
                                             side_effect=lambda argv, **_: sha if "rev-parse" in argv else "#PBS script"))
            active, jobs = set(), []

            def qsub(argv, *, env, **kw):
                jobs.append((env["PC_F_CASE"], env["PC_F_SEED"]))
                job = f"{len(jobs)}.gadi-pbs"
                active.add(job)
                return subprocess.CompletedProcess(argv, 0, job + "\n", "")

            stack.enter_context(patch.object(submit, "_pbs", side_effect=qsub))
            stack.enter_context(patch.object(submit, "_live", side_effect=active.__contains__))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            submit.submit(base, root, runs)
            submit.submit(base, root, runs)
            self.assertEqual(jobs, [("fid_flat", "101"), ("fid_flat", "102")])
            config = json.loads((root / "campaign.json").read_text())
            self.assertEqual(config["commit"], sha)
            work = root / sha
            self.assertEqual((work / "model.json").read_bytes(), model.read_bytes())
            active.clear()
            targets = [row[-1] for row in submit.histories(work)]
            targets[0].parent.mkdir(parents=True)
            targets[0].write_text("{}")
            submit.submit(base, root, runs)
            self.assertEqual(jobs[-1], ("fid_flat", "102"))
            self.assertEqual(len(jobs), 3)
            targets[1].parent.mkdir(parents=True)
            targets[1].write_text("{}")
            submit.submit(base, root, runs)
            self.assertEqual(jobs[-1], ("report", "0"))
            (work / "reports").mkdir()
            (work / "reports" / "summary.json").write_text("{}")
            submit.submit(base, root, runs)
            self.assertEqual(len(jobs), 4)

    def test_partial_campaign_cannot_generate_report(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(submit.subprocess, "run") as run:
            submit.finish_if_ready(Path(tmp))
            run.assert_not_called()
