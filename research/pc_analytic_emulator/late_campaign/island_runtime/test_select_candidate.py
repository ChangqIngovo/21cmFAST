"""Regression tests for development-only selection and immutable prospective choices."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import select_candidate as selector
else:
    import select_candidate as selector


class SelectionTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "models").mkdir()
        (self.root / "reports").mkdir()
        freeze = dict(schema="neutral-island-fit-v1", primary="ordinal",
                      training_seeds=sorted(selector.TRAIN), selected_using_evaluation_seeds=False,
                      training_initial_conditions_sha256={str(s): f"{s:064x}" for s in selector.TRAIN})
        f = self.root / "models" / "freeze.json"
        f.write_text(json.dumps(freeze))
        self.digest = hashlib.sha256(f.read_bytes()).hexdigest()

    def reports(self, fail):
        for seed, grid in selector.summary.KNOWN_EPOCHS.items():
            ic = f"{seed:064x}"
            cases = []
            for z in grid:
                q = 0. if z <= 6 else .1 if z <= 6.5 else .8
                methods = {}
                for i, name in enumerate(selector.summary.METHODS):
                    passed = not fail(name, seed, z, q)
                    # The winner changes if epochs are pooled instead of averaging each seed equally.
                    mae = ([.005, .001] if seed == 77021 else [.001, .006])[i] if i < 2 else .2
                    methods[name] = dict(strict_pass=passed, strict_failed_checks=[] if passed else ["raw_low_k"],
                                         MAE=mae, teacher_xHI_mass=q, teacher_nonzero_cells=int(q > 0),
                                         cores_gt_0p9=dict(teacher=int(q > 0), tp=int(q > 0), iou=1 if q else None),
                                         bands={selector.summary.BAND: dict(max_abs_error=.001 if q else None,
                                                                           mass_normalized_max_abs_error=.001 if q else None)})
                cases.append(dict(seed=seed, z=z, IC_sha256=ic, methods=methods))
            report = dict(complete=True, seed=seed, role="previously inspected", dimension=128, box_cMpc=256.,
                          IC_sha256=ic, primary="ordinal", observed_redshifts=grid,
                          frozen_training_receipt_sha256=self.digest, epochs=cases,
                          strict_summary={n: dict(all_passed=all(c["methods"][n]["strict_pass"] for c in cases))
                                          for n in selector.summary.METHODS})
            (self.root / "reports" / f"seed{seed}.json").write_text(json.dumps(report))

    def test_equal_seed_ranking_and_release_without_teacher_reports(self):
        self.reports(lambda *args: False)
        data = selector.save(self.root)
        self.assertEqual(data["selected_model"], "frozen_v2")
        self.assertEqual(data["selected_late_model"], "frozen_v2")
        self.assertEqual(data["ranked_candidates"][0]["equal_seed_partial_mean_MAE"], .003)
        self.assertEqual(selector.verified(self.root)[0], data)
        self.assertEqual(selector.save(self.root), data)
        # The model-serving entry point must remain independent of validation fields.
        for p in (self.root / "reports").iterdir():
            p.unlink()
        self.assertEqual(selector.load_selection(self.root), data)

    def test_full_and_late_scopes_and_immutable_selection(self):
        self.reports(lambda name, seed, z, q: z == 8.5)
        first = selector.save(self.root)
        self.assertIsNone(first["selected_model"])
        self.assertEqual(first["selected_late_model"], "frozen_v2")
        self.reports(lambda name, seed, z, q: z in (8.5, 6.5))
        with self.assertRaises(ValueError):
            selector.verified(self.root)
        with self.assertRaises(ValueError):
            selector.save(self.root)
        new = selector.build(self.root)
        self.assertIsNone(new["selected_model"])
        self.assertIsNone(new["selected_late_model"])
        self.assertIn(new["diagnostic_candidate"], selector.summary.METHODS)

    def test_incomplete_or_reused_known_history_fails(self):
        for mode in ("grid", "ic", "freeze"):
            self.reports(lambda *args: False)
            f = self.root / "reports" / "seed95417.json"
            report = json.loads(f.read_text())
            if mode == "grid":
                report["epochs"].pop()
            elif mode == "ic":
                report["IC_sha256"] = f"{77021:064x}"
            else:
                report["frozen_training_receipt_sha256"] = "0" * 64
            f.write_text(json.dumps(report))
            with self.assertRaises(ValueError, msg=mode):
                selector.build(self.root)


if __name__ == "__main__":
    unittest.main()
