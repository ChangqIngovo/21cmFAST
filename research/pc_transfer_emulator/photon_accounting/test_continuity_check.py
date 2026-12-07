"""Regression tests for the localized and mass-weighted continuity measurements."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research.pc_transfer_emulator.native_replay import replay as stock_replay
from tools.validate_lagrangian_slope import sha

from .continuity_check import (
    _brackets,
    _campaign_build,
    _check_pair,
    _criteria,
    _response,
    _validate_matched_arrays,
)


class ContinuityTests(unittest.TestCase):
    """Distinguish a compensating spatial jump from smooth photon absorption."""

    def test_a_local_exchange_can_conserve_every_photon(self) -> None:
        """Opposing changes in unequal-density cells cancel only in the signed sum."""
        capacity = np.array([1.0, 2.0, 1.0])
        selected = (0,)
        left = np.array([1.0, 0.3, 0.8])
        right = np.array([0.6, 0.5, 0.79996])
        out = _response(left, right, capacity, selected, 0.4, 0.40001)
        np.testing.assert_allclose(out["delta_ions_per_H"], 0.00001, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            out["delta_ions_minus_expected"], 0.0, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(out["mass_weighted_l1"], 0.20001, rtol=0, atol=1e-12)
        np.testing.assert_allclose(out["max_abs_cell_change"], 0.4, rtol=0, atol=1e-12)

    def test_refinement_preserves_a_single_crossing(self) -> None:
        """All nested intervals enclose the same selected native cell and level."""

        def forward(factor: float) -> np.ndarray:
            return np.array([0.8 if factor < 1.013 else 0.0, 1 - factor / 2])

        index, level, brackets = _brackets(forward, depth=16)
        assert index == (0,)
        np.testing.assert_allclose(level, 0.4, rtol=0, atol=1e-12)
        assert all(a < 1.013 <= b for a, b in brackets.values())
        np.testing.assert_allclose(
            (brackets[16][1] - brackets[16][0]) / (brackets[0][1] - brackets[0][0]),
            2**-16,
            rtol=1e-9,
            atol=1e-15,
        )

    def test_balanced_exchange_fails_local_and_l1_criteria(self) -> None:
        """Detect a persistent local jump even when every endpoint closes."""
        initial = np.array([1.0, 0.0, 0.5])
        final = np.array([0.0, 1.0, 0.5])
        step = _response(initial, final, np.ones(3), (0,), 0.5, 0.50000001)
        scores = _criteria(step, step)
        assert scores["endpoint_mass"]
        assert not scores["max_abs_cell_contracts"]
        assert not scores["mass_weighted_l1_contracts"]

    def test_cannot_report_an_uncrossed_field(self) -> None:
        """Reject a source where no decreasing excursion-set crossing is resolved."""
        with np.testing.assert_raises_regex(ValueError, "bracket"):
            _brackets(lambda _factor: np.ones(4), depth=12)

    def test_campaign_arrays_detect_altered_source_and_cast_types(self) -> None:
        """Reject an altered source or implicitly narrowed capacity even if the archive opens."""
        fields = {
            k: np.ones((2, 2, 2), dtype=d) for k, d in stock_replay.DTYPES.items()
        }
        receipt = {"array_sha256": stock_replay.fingerprint(fields)}
        _validate_matched_arrays(fields, receipt, 2)
        fields["s"][0, 0, 0] = 0.8
        with np.testing.assert_raises_regex(ValueError, "hash"):
            _validate_matched_arrays(fields, receipt, 2)
        fields["c"] = fields["c"].astype(np.float32)
        with np.testing.assert_raises_regex(ValueError, "dtype"):
            _validate_matched_arrays(fields, receipt, 2)

    def test_production_pins_extension_contents_and_tables_directory(self) -> None:
        """The executable and its tables must come from the recorded campaign build."""
        with TemporaryDirectory() as directory:
            work = Path(directory) / "test-revision"
            build = work / "build"
            native = build / "native_build"
            source = native / "source"
            source.mkdir(parents=True)
            library = source / "module.so"
            library.write_bytes(b"A")
            (build / "revision.txt").write_text(work.name)
            (native / "build_manifest.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "run": str(build.resolve()),
                        "extension": library.name,
                        "extension_sha256": sha(library),
                    }
                )
            )
            assert _campaign_build(work) == (library, source / "src/py21cmfast")
            library.write_bytes(b"B")
            with np.testing.assert_raises_regex(ValueError, "binary"):
                _campaign_build(work)

    def test_campaign_comparison_checks_shared_matching_target_and_initial_state(
        self,
    ) -> None:
        """A mismatched target or failed stock replay invalidates the slope pair."""
        a = {
            "seed": 1,
            "z": 7.5,
            "capacity_sha256": "density",
            "hires_density_sha256": "IC",
            "matched_target_archive_sha256": "target",
            "stock_archive_reproduced": True,
            "alpha_esc": -0.5,
        }
        b = dict(a, alpha_esc=0.5)
        assert _check_pair([a, b])
        assert not _check_pair([a, dict(b, matched_target_archive_sha256="other")])
        assert not _check_pair([a, dict(b, stock_archive_reproduced=False)])
