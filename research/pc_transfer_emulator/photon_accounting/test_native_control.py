import copy
import json

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from research.pc_transfer_emulator.photon_accounting import native_control as native


class NativeControlTests(unittest.TestCase):
    def reader_metrics(self, source, capacity, neutral, status):
        emitted = float(np.sum(source))
        used = float(np.sum(capacity * (1 - neutral)))
        return dict(pc_status=status, pc_evaluations=3, pc_ionized_atoms=used, pc_photons=emitted,
                    pc_remaining_photons=emitted-used, pc_budget_residual=0., pc_recombinations=0.,
                    pc_xray_ionized_atoms=0., pc_count_tolerance=float(8*np.finfo(np.float32).eps*emitted))

    def test_delivered_counts_include_stored_reservoir(self):
        source = np.full((4,)*3, 2., np.float32)
        c = np.ones_like(source, dtype=np.float64)
        x = np.zeros_like(source)
        audit = self.reader_metrics(source, c, x, 2)
        result = native.audit_field(source, c, x, audit)
        self.assertEqual(result["relative_ledger"], 0.)
        self.assertEqual(result["ionization_error_per_atom"], 0.)
        self.assertEqual(result["pc_remaining_photons"], 64.)
        with self.assertRaisesRegex(ValueError, "disagree"):
            native.audit_field(source, c, x, dict(audit, pc_remaining_photons=0.))
        with self.assertRaisesRegex(ValueError, "Inactive"):
            native.audit_field(source, c, x, dict(audit, pc_status=0))

    def test_zero_and_float_residual(self):
        shape = (4,)*3
        c, x = np.ones(shape), np.ones(shape, np.float32)
        for budget in (0., 3.e-10):
            s = np.full(shape, budget)
            audit = self.reader_metrics(s, c, x, 1 if budget == 0 else 3)
            result = native.audit_field(s, c, x, audit)
            self.assertEqual(result["relative_ledger"], 0.)
            self.assertAlmostEqual(result["ionization_error_per_atom"], -budget)

    def test_replay_requires_stock_and_repaired_paths_then_resumes(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            path = work / "native.npz"
            x = np.full((4,)*3, .75, np.float32)
            s, c = 1-x, np.ones_like(x, dtype=np.float64)
            fields = dict(x=x, s=s, c=c)
            np.savez(path, **fields)
            h = native.stock.fingerprint(fields)
            receipt = dict(z=7.5, identity=dict(seed=79), archive_sha256=native.stock.digest(path),
                           array_sha256=h, initial_density_sha256="init")
            metrics = native.audit_field(s, c, x, self.reader_metrics(s, c, x, 1))
            with patch.object(native, "_base_inputs"), patch.object(native, "_verify_build", return_value="binary"), \
                    patch.object(native, "_regenerate", side_effect=[(x, {}), (x, metrics)]) as run:
                actual, audit = native.evaluate(path, receipt, z=7.5, seed=79, work=work)
                self.assertEqual([v.kwargs["corrected"] for v in run.call_args_list], [False, True])
                self.assertEqual(audit["pc_status"], 1)
                np.testing.assert_array_equal(actual, x)
                _, cached = native.evaluate(path, receipt, z=7.5, seed=79, work=work)
                self.assertEqual(audit, cached)
                self.assertEqual(run.call_count, 2)
                with self.assertRaisesRegex(ValueError, "Archive"):
                    native.evaluate(path, receipt, z=6.5, seed=79, work=work)
                wrong = copy.deepcopy(receipt)
                wrong["array_sha256"]["x"] = "other"
                with self.assertRaisesRegex(ValueError, "damaged"):
                    native.evaluate(path, wrong, z=7.5, seed=79, work=work)
                audit_path = next((work / "native_corrected").rglob("audit.json"))
                record = json.loads(audit_path.read_text())
                record["pc_photons"] += 1
                audit_path.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, "damaged"):
                    native.evaluate(path, receipt, z=7.5, seed=79, work=work)


    def test_hash_mismatch_uses_archived_grids_and_preserves_observed_hash(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            path = work / "native.npz"
            x = np.full((4,) * 3, .75, np.float32)
            fields = dict(x=x, s=1-x, c=np.ones_like(x, dtype="f8"))
            np.savez(path, **fields)
            receipt = dict(z=7.5, identity=dict(seed=79), archive_sha256=native.stock.digest(path),
                           array_sha256=native.stock.fingerprint(fields), initial_density_sha256="saved_ic")
            failure = native.RegenerationMismatch("hires_density", "saved_ic", "observed_ic")
            fallback_result = (x, dict(stock_xhi_sha256="new_stock_hash", max_abs_stock_xhi_difference=1.e-7,
                                        stock_xhi_absolute_tolerance=native.STOCK_FIELD_ATOL))
            with patch.object(native, "_base_inputs"), patch.object(native, "_verify_build", return_value="bin"), \
                    patch.object(native, "_regenerate", side_effect=failure), \
                    patch.object(native, "_fixed_grid_fallback", return_value=fallback_result) as fallback:
                with self.assertRaises(native.RegenerationMismatch):
                    native.evaluate(path, receipt, z=7.5, seed=79, work=work, allow_archive_fallback=False)
                _, rec = native.evaluate(path, receipt, z=7.5, seed=79, work=work)
                self.assertEqual(rec["regeneration_mismatch"], failure.details)
                self.assertEqual(rec["stock_xhi_sha256"], "new_stock_hash")
                self.assertEqual(rec["evidence_mode"], "archived_source_density")
                self.assertEqual(rec["archived_stock_xhi_sha256"], receipt["array_sha256"]["x"])
                self.assertEqual(native.evaluate(path, receipt, z=7.5, seed=79, work=work)[1], rec)
                self.assertEqual(fallback.call_count, 1)
            root = work / "other_run"
            with patch.object(native, "_base_inputs"), patch.object(native, "_verify_build", return_value="bin"), \
                    patch.object(native, "_regenerate", side_effect=ValueError("invalid budget")), \
                    patch.object(native, "_fixed_grid_fallback") as fallback:
                with self.assertRaisesRegex(ValueError, "invalid budget"):
                    native.evaluate(path, receipt, z=7.5, seed=79, work=root)
                fallback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
