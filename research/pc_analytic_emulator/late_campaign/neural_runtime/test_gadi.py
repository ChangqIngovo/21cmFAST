"""Verify the Gadi release can extend archived histories without changing training."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import gadi


class TestGadiHistories(unittest.TestCase):
    def test_add_two_evaluation_snapshots_to_verified_legacy_history(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "old"
            def manifest(seed, zs):
                path = old / "inputs" / f"seed{seed}" / "records.json"
                rows = [dict(seed=seed, redshift=z, initial_conditions_sha256="realization",
                             sha256={}, archived=True) for z in zs]
                gadi.archive.freeze(path, rows)
                seal = old / "jobs" / f"prepare_{seed}.sha256"
                seal.parent.mkdir(exist_ok=True)
                seal.write_text(f"{gadi.archive.digest(path)}  {path.relative_to(old)}\n")
            manifest(88241, gadi.TRAIN_EPOCHS)
            manifest(77011, gadi.EVAL_EPOCHS)
            extra = [6.325, 6.275]
            calls = []
            initial = "realization"
            def generate(parent, out, *, seeds, redshifts, dimension, highres_dimension, threads):
                calls.append((seeds, redshifts))
                return [dict(seed=seeds[0], redshift=z, dimension=128, highres_dimension=384,
                             box_len=256., native_directory=out/"native", teacher_fields=out/"truth",
                             native_sha256={"source.npz":"n"}, teacher_sha256="t",
                             initial_conditions_sha256=initial) for z in redshifts]
            env = {k: str(root / k) for k in ("PC_LATE_PARENT", "PC_CORE_ROOT", "PC_ISLAND_CACHE", "PC_ISLAND_ROOT")}
            env.update(PC_CORRECTION_ROOT=str(old), PC_NEURAL_EXPOSURE_CACHE="")
            with (patch.dict(os.environ, env), patch.dict(sys.modules, series_teacher=SimpleNamespace(generate=generate)),
                  patch.object(gadi, "teacher_design", return_value="parent"),
                  patch.object(gadi, "inspect", return_value={"native_physics":"id"}),
                  patch.object(gadi, "attest_teacher", return_value={"sha256":"proof"})):
                gadi.prepare(root/"new", 88241)
                rows = gadi.archive.read(root/"new/inputs/seed88241/records.json")
                self.assertEqual([r["redshift"] for r in rows], gadi.EVAL_EPOCHS)
                self.assertEqual(sum(r.get("archived", False) for r in rows), 46)
                self.assertEqual(calls, [([88241], extra)])
                training_plan = gadi.choose_sources(77011)
                tr = gadi.assemble(training_plan, 77011, root/"training", "parent")
                self.assertEqual([r["redshift"] for r in tr], gadi.TRAIN_EPOCHS)
                self.assertEqual(len(calls), 1)
                self.assertEqual(len(gadi.choose_sources(88231)["missing"]), 48)
                initial = "different"
                with self.assertRaisesRegex(ValueError, "mixed full history"):
                    gadi.prepare(root/"mismatch", 88241)
