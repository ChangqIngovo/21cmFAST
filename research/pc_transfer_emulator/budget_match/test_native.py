import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from research.pc_transfer_emulator.budget_match import native


class NativeBudgetMatchTests(TestCase):
    def test_measured_shape_and_budget_must_both_match(self):
        original = np.array([0., 1., 3.], dtype=np.float32)
        self.assertEqual(native.measure_match(original, original * 3, 4.)["yield_factor"], 3.)
        with self.assertRaisesRegex(ValueError, "source_shape_relative_l1"):
            native.measure_match(original, np.array([3., 0., 9.]), 4.)
        with self.assertRaisesRegex(ValueError, "budget_relative_error"):
            native.measure_match(original, original, 4.)
        np.testing.assert_equal(native.measure_match(original*0, original*0, 0.)["yield_factor"], 1.)
        with self.assertRaisesRegex(ValueError, "zero budget"):
            native.yield_factor(0, 2)

    def test_epoch_replays_native_once_and_verifies_cached_receipts(self):
        scenario = "fid_falling"
        seed, z = 107031, 6.25
        source = np.arange(8, dtype="f4").reshape(2, 2, 2)
        capacity = np.ones_like(source, dtype="f8")
        base = dict(seed=seed, native_runtime={"binary": "example"},
                    native_template_sha256=native.stock.TEMPLATE_SHA, geometry=native.GEOMETRY)
        ic_hash = "b" * 64

        def write_coeval(dest, identity, s, x):
            dest.mkdir(parents=True)
            series = dict(identity=identity, initial_density_sha256=ic_hash)
            (dest / "native_run.json").write_text(json.dumps(series))
            path = dest / f"z{z:g}.npz"
            np.savez(path, s=s, c=capacity, x=np.full_like(source, x))
            receipt = dict(**series, z=z, archive_sha256=native.stock.digest(path))
            path.with_suffix(".json").write_text(json.dumps(receipt))
            return series

        def replay(seed_arg, n, hires, box, epochs, stockdir, *, astro_overrides):
            self.assertEqual((seed_arg, n, hires, box, epochs), (seed, 128, 384, 256., [z]))
            self.assertEqual(astro_overrides, dict(F_ESC10_ACG=-1.22, ALPHA_ESC=-.5, POP2_ION=10000.))
            write_coeval(stockdir, dict(base, astro_overrides=astro_overrides), source*2, .25)

        with TemporaryDirectory() as tmp, patch.object(native.stock, "replay", side_effect=replay) as call:
            tmp = Path(tmp)
            records = {}
            for name, alpha, s in ((scenario, -.5, source), ("fid_flat", 0., source[::-1]*2)):
                folder = tmp / name
                identity = dict(base, astro_overrides=dict(F_ESC10_ACG=-1.22, ALPHA_ESC=alpha))
                records[name] = folder, write_coeval(folder, identity, s, .75)
            output = tmp / "out"
            result = native._match_epoch(output, scenario, seed, z, records, 5000.)
            dest = output / "native" / scenario / f"seed{seed}" / f"z{z:g}"
            self.assertEqual(result["budget_relative_error"], 0.)
            self.assertEqual(result["source_shape_relative_l1"], 0.)
            self.assertEqual(native.read_match(dest), result)
            with np.load(dest / "native.npz") as archive:
                self.assertTrue(np.all(archive["x"] == .25))
            self.assertEqual(native._match_epoch(output, scenario, seed, z, records, 5000.), result)
            call.assert_called_once()
            (dest / "match.json").write_text(json.dumps(dict(result, budget_matched_mean=8.)))
            with self.assertRaisesRegex(ValueError, "Stored photon budget"):
                native.read_match(dest)
