import contextlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import submit


class ShardSubmissionTests(unittest.TestCase):
    def test_submit_resume_report(self):
        with TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            base = Path(tmp)
            root, prior, parent = (base / name for name in ("output", "previous", "parent"))
            parent.mkdir()
            for name in ("runtime.env", "compiler_path.txt", "native_source_path.txt", "python_path.txt"):
                (parent / name).touch()
            for case in ("fid_falling", "fid_flat", "fid_rising"):
                for seed in submit.SEEDS:
                    dest = prior / "native" / case / f"seed{seed}"
                    dest.mkdir(parents=True)
                    (dest / "native_run.json").write_text("{}")
            stack.enter_context(patch.dict(submit.os.environ, {"PC_BUDGET_PRIOR": str(prior), "PC_LATE_PARENT": str(parent)}))
            sha = "f" * 40
            stack.enter_context(patch.object(submit.subprocess, "check_output",
                                             side_effect=lambda args, **_: sha if "rev-parse" in args else "script"))
            calls, active = [], set()

            def schedule(argv, *, env, **kwargs):
                self.assertEqual(kwargs["input"], "script")
                self.assertEqual(env["PC_BM_PRIOR"], str(prior))
                calls.append(env["PC_BM_TASK"])
                job = f"{len(calls)}.gadi-pbs"
                active.add(job)
                return subprocess.CompletedProcess(argv, 0, job + "\n", "")

            stack.enter_context(patch.object(submit, "_pbs", side_effect=schedule))
            stack.enter_context(patch.object(submit, "current_job",
                                             side_effect=lambda a: a["job_id"] if a["job_id"] in active else None))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            submit.submit(base, root, base)
            submit.submit(base, root, base)
            tasks = list(submit.partitions())
            self.assertEqual(calls, [t[0] for t in tasks])
            self.assertEqual(len(calls), 12)
            self.assertEqual(len(set(calls)), 12)
            work = root / sha
            active.discard("1.gadi-pbs")
            submit.submit(base, root, base)
            self.assertEqual(calls[-1], tasks[0][0])
            self.assertEqual(len(calls), 13)
            # No completed marker before both physics modules return. On the last
            # successful worker the reporter is invoked, and can itself be retried.
            for key, seed, shard in tasks[:-1]:
                submit.finish(work, seed, shard)
                r = json.loads(submit.receipt(work, key).read_text())
                self.assertEqual(r["redshifts"], list(submit.redshifts()[shard::submit.SHARDS]))
            with patch.object(submit.subprocess, "run", side_effect=RuntimeError("interrupted")):
                with self.assertRaises(RuntimeError):
                    submit.finish(work, *tasks[-1][1:])
            active.clear()
            submit.submit(base, root, base)
            self.assertEqual(calls[-1], "report")
            def publish(argv, check):
                self.assertTrue(check)
                self.assertEqual(argv[-2:], ["--root", str(work)])
                (work / "reports").mkdir()
                (work / "reports" / "summary.json").write_text("{}")
            with patch.object(submit.subprocess, "run", side_effect=publish) as mocked:
                submit.finish(work)
                submit.finish(work)
                mocked.assert_called_once()
            submit.submit(base, root, base)
            self.assertEqual(len(calls), 14)

    def test_reject_writing_to_prior(self):
        with TemporaryDirectory() as tmp, patch.dict(submit.os.environ, {"PC_BUDGET_PRIOR": tmp}):
            out = Path(tmp) / "would_modify_prior"
            with self.assertRaises(ValueError):
                submit.submit(Path(tmp), out, Path(tmp))
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
