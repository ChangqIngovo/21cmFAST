"""Submit recovery uses mock PBS processes. No scheduler or git write is required."""
from contextlib import redirect_stdout
import fcntl
import io
import json
from pathlib import Path
from subprocess import CompletedProcess
import tempfile
import unittest
from unittest.mock import patch

from . import submit as runner


def proc(args, text="", error=""):
    return CompletedProcess(args, 1 if error else 0, text, error)


class FakePBS:
    def __init__(self):
        self.states = {}
        self.names = {}
        self.submissions = []
        self.reject_seed = None
        self.drop_dependency = None
        self.error = None

    def __call__(self, args, **kwargs):
        if args[0] == "qstat":
            if self.error:
                return proc(args, error=self.error)
            state = self.states.get(args[-1])
            return proc(args, f"    job_state = {state}\n") if state else proc(args, error="qstat: Unknown Job Id")
        if args[0] == "qselect":
            return proc(args, self.names.get(args[-1], ""))
        assert args[0] == "qsub"
        self.submissions.append((args, kwargs))
        if int(kwargs["env"]["PC_SEED"]) == self.reject_seed:
            return proc(args, error="quota")
        if self.drop_dependency and "-W" in args:
            self.states.pop(self.drop_dependency, None)
            self.drop_dependency = None
            return proc(args, error="Unknown dependency")
        job = f"{len(self.submissions)}.gadi-pbs"
        self.names[args[args.index("-N") + 1]] = job
        self.states[job] = "Q"
        return proc(args, job + "\n")


class TestSubmit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "run"
        self.repo = Path(self.tmp.name)
        self.commit = "a" * 40
        self.seeds = (7, 9, 20, 30, 40, 50)
        self.fake = FakePBS()
        self.finished = set()
        self.gitreplay = self.enter_context(patch.object(runner.subprocess, "run", return_value=proc([], "#PBS\n")))
        self.enter_context(patch.object(runner, "_pbs", self.fake))
        self.enter_context(patch.object(runner, "seeds", lambda: self.seeds))
        self.enter_context(patch.object(runner, "CONTROL_SEEDS", (7, 9)))
        self.enter_context(patch.object(runner, "seed_finished", lambda r, c, s: s in self.finished))
        self.enter_context(redirect_stdout(io.StringIO()))

    def enter_context(self, manager):
        value = manager.__enter__()
        self.addCleanup(manager.__exit__, None, None, None)
        return value

    def submit(self, lanes=2):
        return runner.submit(self.root, self.repo, self.commit, lanes)

    def journal(self):
        return self.root / "campaigns" / self.commit / "submission.json"

    def attempts(self):
        return json.loads(self.journal().read_text())["attempts"]

    def test_chain_pin_resume_and_scored_failure(self):
        self.assertEqual(self.submit(), 0)
        self.assertEqual([r["seed"] for r in self.attempts()], list(self.seeds))
        self.assertEqual([r["depends_on"] for r in self.attempts()],
                         [[], [], ["1.gadi-pbs"], ["2.gadi-pbs"], ["3.gadi-pbs"], ["4.gadi-pbs"]])
        args, kw = self.fake.submissions[2]
        self.assertIn("depend=afterany:1.gadi-pbs", args)
        self.assertEqual(kw["cwd"], self.repo)
        self.assertEqual(kw["input"], "#PBS\n")
        self.assertIn(f"{self.commit}:{runner.PBS_SCRIPT}", self.gitreplay.call_args.args[0])
        for key, value in (("PC_COMMIT",self.commit), ("PC_SEED","20"), ("PC_METHOD",runner.METHOD),
                           ("PC_VALIDATION_ROOT",str(self.root)), ("PC_CAMPAIGN_REPORT","1")):
            self.assertIn(key, args[args.index("-v")+1].split(","))
            self.assertEqual(kw["env"][key], value)
        self.fake.states.update({"1.gadi-pbs":"F", "2.gadi-pbs":"R", "3.gadi-pbs":"H"})
        self.fake.states.pop("4.gadi-pbs")
        self.finished = {7}  # a scientific failure with complete receipts also stays complete
        self.submit()
        self.assertEqual(len(self.fake.submissions), 7)
        retry = self.attempts()[-1]
        self.assertEqual((retry["seed"],retry["attempt"],retry["depends_on"]), (30,2,["2.gadi-pbs","6.gadi-pbs"]))
        self.assertNotEqual(retry["log"], self.attempts()[3]["log"])

    def test_partial_submit_recovery(self):
        self.fake.reject_seed = 30
        with self.assertRaisesRegex(RuntimeError, "quota"):
            self.submit()
        self.assertEqual(len(self.attempts()), 4)
        self.fake.reject_seed = None
        self.submit()
        self.assertEqual([r["seed"] for r in self.attempts()], [7,9,20,30,30,40,50])
        self.assertTrue(self.attempts()[3]["ended"])
        self.assertEqual(self.attempts()[4]["depends_on"], ["2.gadi-pbs"])

    def test_recover_lost_id_and_refuse_unknown_scheduler_status(self):
        self.submit()
        meta = json.loads(self.journal().read_text())
        meta["attempts"][0].pop("job_id")
        self.journal().write_text(json.dumps(meta))
        self.submit()
        self.assertEqual(self.attempts()[0]["job_id"], "1.gadi-pbs")
        self.fake.error = "qstat: cannot connect to server"
        with self.assertRaisesRegex(RuntimeError, "cannot connect"):
            self.submit()
        self.assertEqual(len(self.fake.submissions), 6)

    def test_dependency_purged_between_qstat_and_qsub(self):
        self.fake.drop_dependency = "1.gadi-pbs"
        self.submit()
        self.assertEqual(len(self.fake.submissions), 7)
        self.assertEqual(self.attempts()[2]["depends_on"], [])
        self.assertNotIn("-W", self.fake.submissions[3][0])

    def test_resize_and_concurrent_submission(self):
        self.submit()
        self.fake.states["1.gadi-pbs"] = self.fake.states["2.gadi-pbs"] = "F"
        self.submit(lanes=1)
        self.assertEqual(len(self.fake.submissions), 8)
        self.assertEqual(set(self.attempts()[6]["depends_on"]), {"5.gadi-pbs","6.gadi-pbs"})
        with self.journal().with_name("submit.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(RuntimeError,"already active"):
                self.submit()
        self.assertEqual(len(self.fake.submissions), 8)


if __name__ == "__main__":
    unittest.main()
