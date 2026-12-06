import ctypes
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from research.pc_transfer_emulator.causal_opaque import packed
from research.pc_transfer_emulator.opacity_network import hybrid
from research.pc_transfer_emulator.photon_accounting.finite_learned import solve_frozen

MODEL = Path(hybrid.__file__).with_name("model.json")
PUBLIC_SHA = "bfdabecce25ccf41646ab6406e587fcd11c687390af6d16c203992f35627d648"


class FiniteLearnedTests(TestCase):
    def test_endpoint_reads_transported_cell_without_global_subtraction(self):
        c = np.ones((8, 8, 8))
        c.flat[7] = 1.e-20
        s = c.copy()
        ions = c.copy()
        ions.flat[7] = np.nextafter(c.flat[7], 0.)
        gap = c.flat[7] - ions.flat[7]
        class Kernel:
            def pc_packed_reference(self, n, workers, src, w, cap, d, k, tol, ia, ua, ea, ev):
                array = np.ctypeslib.as_array((ctypes.c_double * n**3).from_address(ia))
                array[:] = ions.ravel()
                ctypes.c_longdouble.from_address(ua).value = gap
                return 0
        audit, inventory = {}, {}
        field, reserve, _ = packed.propagate(s, c, Kernel(), threads=1, audit=audit, inventory=inventory)
        np.testing.assert_array_equal(inventory["absorbed"], ions)
        self.assertEqual(field.flat[7], 1. - ions.flat[7]/c.flat[7])
        self.assertGreater(field.flat[7], 0.)
        self.assertNotEqual(field.flat[7], gap/c.flat[7])
        self.assertGreater(audit["unprocessed"], 0)
        self.assertEqual(audit["escaped"], 0)
        self.assertEqual(len(packed.propagate(s, c, Kernel(), threads=1)), 3)
        # The scalar target rounded to zero erases the one physical cell in the old readout.
        self.assertEqual(1 - (s.sum(dtype=np.longdouble)-reserve)/c.sum(dtype=np.longdouble), 0.)
        model = json.loads(MODEL.read_text())
        with patch.object(hybrid.packed, "propagate", return_value=(field, reserve, 0.)) as send:
            def propagate(*args, **kw):
                if kw["audit"] is not None:
                    kw["audit"].update(audit)
                return field, reserve, 0.
            send.side_effect = propagate
            old, _, _ = hybrid.predict(model, s, c, 7., box=256.)
            raw, data = solve_frozen(s,c,redshift=7.,box_len=256.,threads=1,model_path=MODEL,
                                     expected_sha256=PUBLIC_SHA)
        self.assertEqual(old.max(), 0.)
        self.assertEqual(raw.flat[7], field.flat[7])
        self.assertEqual(data["neutral_atoms"], c.flat[7]*field.flat[7])
        self.assertLess(data["relative_ledger"], 1.e-10)

    def test_direct_and_wrong_model_identity(self):
        s = np.zeros((8,)*3)
        y,a = solve_frozen(s,np.ones_like(s),redshift=20.,box_len=16.,threads=1,
                           model_path=MODEL,expected_sha256=PUBLIC_SHA)
        np.testing.assert_array_equal(y, np.ones_like(s))
        self.assertEqual((a["escaped"], a["unprocessed"], a["relative_ledger"]), (0.,0.,0.))
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            solve_frozen(s,np.ones_like(s),redshift=20.,box_len=16.,threads=1,model_path=MODEL)
