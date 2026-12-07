"""Translation against homogeneous absorbers must leave scalar observables invariant."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .source_translation import compare, summarize


class TranslationTests(unittest.TestCase):
    """Check that translating the sources in uniform gas preserves finite histories."""

    def test_periodic_translation_in_uniform_gas(self) -> None:
        """Recover zero paired differences for translated copies of the same emitter."""
        gas = np.ones((4, 4, 4))
        source = np.zeros_like(gas, dtype="f4")
        source[0, 0, 0] = 5.0
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, alpha, s in (
                ("falling", -0.5, source),
                ("rising", 0.5, np.roll(source, 1, axis=0)),
            ):
                folder = root / f"matched_{name}"
                folder.mkdir()
                np.savez(folder / "fields.npz", s=s, c=gas)
                meta = {
                    "seed": 1,
                    "z": 7.5,
                    "N": 4,
                    "DIM": 12,
                    "L": 16.0,
                    "hires_density_sha256": "ic",
                    "arm": "matched",
                    "alpha_esc": alpha,
                    "native_audit": {"emitted_per_atom": 5 / 64},
                }
                (folder / "identity.json").write_text(json.dumps(meta))
            result = compare(root, directions=24, doses=4, threads=1)
        for record in result["translations"].values():
            for key in ("xHI_volume", "xHI_mass", "cov_xHI_delta", "cov_source_delta"):
                assert abs(record["rising_minus_falling"][key]) < 1e-14
            assert all(
                v["peak_normalized_source_power_error"] < 1e-12
                for v in record["cases"].values()
            )
        means = summarize([result])
        assert abs(means["translated"]["xHI_volume"]["mean"]) < 1e-14
