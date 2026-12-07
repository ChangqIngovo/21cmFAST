"""Exercise the read-only sampling status CLI with PBS history and retries."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PROGRAM = Path(__file__).with_name("pc_sampling_status.py")


class SamplingStatusTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "sampling"
        self.jobs = self.root / "jobs"
        self.logs = self.root / "logs"
        self.jobs.mkdir(parents=True)
        self.logs.mkdir()
        qstat = self.base / "qstat"
        qstat.write_text("""#!/bin/sh
for id do :; done
case "$id" in
10.pbs) echo '    job_state = R' ;;
11.pbs) echo '    job_state = Q' ;;
12.pbs)
    case "$*" in
    *x*) printf '    job_state = F\\n    Exit_status = 1\\n    Error_Path = gadi:%s\\n' "$ERR_LOG" ;;
    *) echo "qstat: $id Job has finished, use -x or -H to obtain historical job information" >&2; exit 1 ;;
    esac ;;
*) echo "qstat: Unknown Job Id $id" >&2; exit 153 ;;
esac
""")
        qstat.chmod(0o755)
        self.error_log = self.logs / "prepare_77016_20261201T010000_300.err"
        self.env = dict(os.environ, PATH=str(self.base) + os.pathsep + os.environ["PATH"],
                        ERR_LOG=str(self.error_log))

    def job(self, stage, number):
        (self.jobs / (stage + ".id")).write_text(str(number) + ".pbs\n")

    def output(self):
        result = subprocess.run([sys.executable, str(PROGRAM), "--root", str(self.root)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=self.env, universal_newlines=True)
        return result.stdout

    def test_receipts_running_and_queued(self):
        artifact = self.root / "inputs.json"
        artifact.write_bytes(b"done")
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        (self.jobs / "fit_3.sha256").write_text(digest + "  inputs.json\n")
        self.job("prepare_77014", 10)
        self.job("prepare_77015", 11)
        out = self.output()
        for stage, state in (("fit_3", "VERIFIED"), ("prepare_77014", "R"),
                             ("prepare_77015", "Q"), ("compare", "NOT_SUBMITTED")):
            self.assertRegex(out, rf"(?m)^.*\b{stage}\b.*\b{state}\b.*$")
        self.assertFalse((self.root / "reports").exists())

    def test_terminal_failure_uses_current_job_log(self):
        self.job("prepare_77016", 12)
        self.error_log.write_text("ValueError: current simulation failed\n")
        stale = self.logs / "prepare_77016_20261202T020000_400.err"
        stale.write_text("ValueError: unrelated previous attempt\n")
        out = self.output()
        self.assertRegex(out, r"(?m)^.*\bprepare_77016\b.*\bFAILED\b")
        self.assertIn("current simulation failed", out)
        self.assertNotIn("unrelated previous attempt", out)

    def test_unknown_job_is_not_assumed_successful(self):
        self.job("fit_3", 99)
        stale = self.logs / "fit_3_20261201T090000_200.err"
        stale.write_text("ValueError: obsolete job failed\n")
        stale.with_suffix(".out").write_text("   Job Id:     98.pbs\n")
        out = self.output()
        self.assertRegex(out, r"(?m)^.*\bfit_3\b.*\bNO_RECEIPT\b")
        self.assertNotIn("obsolete job failed", out)

    def test_purged_job_uses_matching_accounting_footer(self):
        self.job("fit_3", 99)
        log = self.logs / "fit_3_20261201T090000_200.out"
        log.write_text("   Job Id:     99.pbs\n   Exit Status:  1\n")
        log.with_suffix(".err").write_text("ValueError: actual failure")
        out = self.output()
        self.assertRegex(out, r"(?m)^fit_3\s+FAILED\s+99\.pbs")
        self.assertIn("actual failure", out)


if __name__ == "__main__":
    unittest.main()
