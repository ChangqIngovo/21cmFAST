"""Check paired finite-field contrasts and rejection of a substituted neutral map."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import finite_slope_case as replay


class FiniteSlopeCaseTests(unittest.TestCase):
    """The reported contrast must share the identity of both scored fields."""

    def test_pair_and_hash_guard(self):
        """Use unequal neutral fractions to fix the sign and test a replaced output."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = root / "teacher.csv"
            rows = [
                {
                    "case": slug,
                    "seed": 1,
                    "z": 6.5,
                    "total_capacity": 8,
                    "total_source_photons": 8,
                    "pc_absorbed_photons": 6 - index,
                    "pc_escaped_photons": index + 2,
                    "pc_unresolved_photons": 0,
                    "pc_relative_ledger": 0.0,
                }
                for index, slug in enumerate(replay.SLUGS)
            ]
            with table.open("w") as dest:
                writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            meta = {
                "seed": 1,
                "z": 6.5,
                "box_cMpc": 256.0,
                "cases": {},
                "capacity_sha256": "gas",
                "sweep_sha256": replay.sha(table),
                "budgets_sha256": replay.sha(table),
            }
            for index, slug in enumerate(replay.SLUGS):
                value = 0.25 + index * 0.125
                field = np.full((2, 2, 2), value)
                record = {"source_sha256": slug}
                for family in ("stock", "gadi_stock", "continuous", "gadi_finite"):
                    record.update({f"{family}_volume": value, f"{family}_mass": value})
                meta["cases"][slug] = record
                np.save(root / f"{slug}_finite_xHI.npy", field, allow_pickle=False)
                replay.write(
                    root / f"{slug}_result.json",
                    {
                        "source_sha256": slug,
                        "capacity_sha256": "gas",
                        "model_sha256": replay.MODEL_SHA256,
                        "field_sha256": replay._digest(field),
                        "mass": value,
                        "volume": value,
                        "escaped": 2 + index,
                        "unprocessed": 0.0,
                        "total_capacity": 8.0,
                    },
                )
            replay.write(root / "inputs.json", meta)
            with (
                patch.object(replay, "BUDGETS", table),
                patch.object(replay, "SWEEP", table),
            ):
                target = root / "summary.json"
                archive = root / "fields.npz"
                replay.export(root, target, archive)
                summary = json.loads(target.read_text())
                assert (
                    summary["rising_minus_falling"]["finite_learned"]["volume"] == 0.125
                )
                assert (
                    summary["rising_minus_falling"]["gadi_finite"]["escaped_per_H"]
                    == 0.125
                )
                assert summary["finite_minus_gadi_contrast"]["mass"] == 0.0
                with np.load(archive) as fields:
                    for slug, record in summary["cases"].items():
                        assert (
                            replay._digest(fields[slug])
                            == record["finite_learned"]["field_sha256"]
                        )
                np.save(root / "matched_falling_finite_xHI.npy", np.zeros_like(field))
                with self.assertRaisesRegex(ValueError, "output checksum mismatch"):  # noqa: PT027
                    replay.export(root, target)
