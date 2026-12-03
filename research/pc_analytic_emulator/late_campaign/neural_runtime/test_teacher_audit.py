"""Check scheduling compatibility, native RNG provenance and audit-only recovery."""
import copy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from research.pc_analytic_emulator import data
from . import teacher_audit


class TeacherAuditTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "simulation"
        self.output.mkdir()
        self.parent = Path(tmp.name) / "parent"
        self.config = dict(threads=32, native_threads=1, dimension=128,
                           highres_dimension=384, box_len=256., sigma_cm2=2.7e-18,
                           analytic=dict(directions=96, exposure_steps=32))
        self.identity = dict(configuration=self.config, native_runtime=dict(python_version="3.12.1"))
        self.physics = dict(simulation_options=dict(HII_DIM=128, DIM=384, BOX_LEN=256.))
        self.expected = data.compatibility_signature(
            SimpleNamespace(identity=self.identity, physics=self.physics), allow_mixed_geometry=True)
        self.auditor = Mock(return_value=[dict(seed=77012, redshift=7.)])
        self.simulate = Mock()
        modules = {
            "highres_teacher": SimpleNamespace(teacher_config=Mock(return_value=(self.config, self.expected))),
            "research.pc_analytic.campaign": SimpleNamespace(run=self.simulate, validate_config=lambda cfg: cfg),
            "series_teacher": SimpleNamespace(audited_records=self.auditor),
        }
        self.enterContext(patch.dict(sys.modules, modules))

    def generate(self):
        return teacher_audit.generate(self.parent, self.output, seeds=[77012], redshifts=[7.])

    def test_native_threads_are_audited_outside_the_compatibility_signature(self):
        parent = copy.deepcopy(self.identity)
        del parent["configuration"]["native_threads"]
        single_team = data.compatibility_signature(
            SimpleNamespace(identity=parent, physics=self.physics), allow_mixed_geometry=True)
        self.assertEqual(self.expected, single_team)
        self.assertEqual(self.config["native_threads"], 1)
        inputs = dict(simulation_options=dict(N_THREADS=32),
                      matter_options=dict(SOURCE_MODEL="L-INTEGRAL"),
                      astro_options=dict(RECOMB_MODEL="none", CELL_RECOMB=False, USE_TS_FLUCT=False,
                                         USE_MCGS=False, USE_REIONIZATION_PHOTOHEATING_FEEDBACK=False,
                                         PHOTON_CONS_TYPE="no-photoncons"))
        receipt = dict(identity=dict(inputs=inputs))
        (self.output / "native.json").write_text(json.dumps(receipt))
        files = Mock()
        files.receipt.return_value = receipt
        with self.assertRaisesRegex(ValueError, "Native RNG thread count"):
            data._native(self.output, {}, self.config, self.identity, files)

    def test_incomplete_and_completed_teacher_routes(self):
        self.assertEqual(self.generate(), self.auditor.return_value)
        self.simulate.assert_called_once_with(self.config, self.output)
        self.auditor.assert_called_once_with(self.output, self.config, self.expected)
        self.simulate.reset_mock()
        self.auditor.reset_mock()
        (self.output / "COMPLETED").touch()
        self.assertEqual(self.generate(), self.auditor.return_value)
        self.simulate.assert_not_called()
        self.auditor.assert_called_once_with(self.output, self.config, self.expected)
        self.auditor.side_effect = ValueError("Teacher dataset checksum failed: fields.npz")
        with self.assertRaisesRegex(ValueError, "checksum failed"):
            self.generate()
        self.simulate.assert_not_called()

    def test_reports_physical_and_runtime_mismatches(self):
        (self.output / "COMPLETED").touch()
        received = copy.deepcopy(self.identity)
        received["configuration"]["analytic"]["exposure_steps"] = 16
        received["native_runtime"]["python_version"] = "3.12.2"
        self.auditor.side_effect = ValueError("Teacher physics/runtime differs from the parent's frozen configuration")
        inputs = dict(random_seed=77012, simulation_options=dict(self.physics["simulation_options"], N_THREADS=1))
        row = dict(seed=77012, redshift=7., input=dict(inputs=inputs))
        (self.output / "dataset_manifest.json").write_text(json.dumps(dict(identity=received, samples=[row])))
        with self.assertRaises(ValueError) as caught:
            self.generate()
        for field in ("seed=77012", "configuration.analytic.exposure_steps", "native_runtime.python_version"):
            self.assertIn(field, str(caught.exception))
        self.simulate.assert_not_called()
