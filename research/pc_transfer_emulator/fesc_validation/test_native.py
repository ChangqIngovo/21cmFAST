import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from research.pc_transfer_emulator.fesc_validation import native


class NativeFescTests(TestCase):
    def test_full_generation_then_verified_reuse(self):
        epochs = (7., 6.)
        runtime = {"native_extension_sha256": "a" * 64, "native_package_version": "test"}
        params = {"F_ESC10_ACG": -1.22, "ALPHA_ESC": .5}
        seed = 107031

        def fake_replay(s, n, hires, box, redshifts, dest, *, astro_overrides):
            self.assertEqual((s, n, hires, box, tuple(redshifts)), (seed, 128, 384, 256., epochs))
            self.assertEqual(astro_overrides, params)
            dest.mkdir()
            identity = dict(seed=seed, native_template_sha256=native.native.TEMPLATE_SHA,
                            geometry=native.GEOMETRY, native_runtime=runtime, astro_overrides=params)
            record = dict(identity=identity, initial_density_sha256="b"*64)
            (dest / "native_run.json").write_text(json.dumps(record))
            for z in epochs:
                src = dest / f"z{z:g}.npz"
                np.savez(src, x=np.ones(2))
                receipt = dict(**record, z=z, archive_sha256=native.native.digest(src))
                src.with_suffix(".json").write_text(json.dumps(receipt))

        with TemporaryDirectory() as tmp, patch.object(native, "redshifts", return_value=epochs), \
                patch("research.pc_native_rt.workflow._runtime_identity", return_value=runtime), \
                patch.object(native.native, "replay", side_effect=fake_replay) as simulate:
            path = Path(tmp) / "seed"
            timing = native.generate(seed, -1.22, .5, path)
            self.assertGreater(timing["native_seconds"], 0.)
            self.assertEqual(timing, native.generate(seed, -1.22, .5, path))
            with self.assertRaises(ValueError):
                native.generate(seed, -1.22, -.5, path)
            with (path / "z6.npz").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "failed verification"):
                native.generate(seed, -1.22, .5, path)
            simulate.assert_called_once()

    def test_failed_generation_cannot_publish_a_partial_time(self):
        with TemporaryDirectory() as tmp, patch.object(native.native, "replay", side_effect=RuntimeError):
            path = Path(tmp) / "seed"
            with self.assertRaises(RuntimeError):
                native.generate(101, -1.22, 0, path)
            self.assertFalse(path.exists())

    def test_escape_parameters(self):
        for pair in ((1, .5), (float("nan"), 0), (-1, float("inf"))):
            with self.assertRaises(ValueError):
                native.escape_parameters(*pair)
