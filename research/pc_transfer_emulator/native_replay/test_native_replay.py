"""Check coeval publishing and resume without a native installation."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import replay


class NativeReplayTests(unittest.TestCase):
    def test_stock_entry_publishes_once_and_checks_receipts(self):
        calls = []
        arr = np.ones((2, 2, 2), dtype=np.float32)
        field = SimpleNamespace(get=lambda key: arr)

        def coevals(**kwargs):
            calls.append(kwargs["out_redshifts"])
            for z in kwargs["out_redshifts"]:
                yield SimpleNamespace(redshift=z, ionized_box=field), True

        mocks = {
            "py21cmfast.drivers.coeval": SimpleNamespace(generate_coeval=coevals),
            "py21cmfast.drivers.single_field": SimpleNamespace(compute_initial_conditions=lambda **k: field),
            "py21cmfast.io.caching": SimpleNamespace(OutputCache=Path),
            "research.pc_analytic.campaign": SimpleNamespace(native_inputs_for_seed=lambda t,c,s: {}),
            "research.pc_native_rt.workflow": SimpleNamespace(
                _native_inputs=lambda c,s: ({},{}), _runtime_identity=lambda: {"native":"fixture"}),
            "research.pc_reconsidered.native_driver": SimpleNamespace(
                from_native_coeval=lambda co: SimpleNamespace(source=arr, capacity=arr)),
        }
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, mocks):
            run = Path(tmp)/"native"
            replay.replay(14, 2, 4, 4., [7.,9.], run)
            replay.replay(14, 2, 4, 4., [9.], run)
            self.assertEqual(calls, [[9.,7.]])
            with self.assertRaisesRegex(ValueError, "different native run"):
                replay.replay(15, 2, 4, 4., [6.], run)
            (run/"z9.npz").write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "damaged"):
                replay.replay(14, 2, 4, 4., [9.], run)
