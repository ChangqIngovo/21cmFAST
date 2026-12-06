import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .diagnose import analyze, brief, CASES


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class DiagnosisTests(unittest.TestCase):
    def test_separates_source_escape_and_density_weighting(self):
        audit, pairs = [], []
        for case in sorted(CASES):
            rising = case.endswith("_rising")
            # 100 H atoms, 60 photons, 4 unresolved. The rising source escapes more.
            escaped = 12 if rising else 2
            absorbed = 60 - 4 - escaped
            es_ions = 82 if rising else 51
            row = dict(case=case, seed=1726, z=7.5, total_capacity=100,
                       total_source_photons=60, es_inferred_ionized_atoms=es_ions,
                       pc_absorbed_photons=absorbed, pc_escaped_photons=escaped,
                       pc_unresolved_photons=4, es_xHI_mass=1-es_ions/100,
                       pc_xHI_mass=1-absorbed/100, es_xHI_volume=.25 if rising else .52,
                       pc_xHI_volume=.53 if rising else .48, pc_relative_ledger=0)
            audit.append(row)
        for arm in ("original", "matched"):
            pairs.append(dict(seed=1726, z=7.5, arm=arm, delta_es_xHI_volume=-.27,
                              delta_es_xHI_mass=-.31, delta_pc_xHI_volume=.05,
                              delta_pc_xHI_mass=.1, opposite_volume_ordering="True"))
        with TemporaryDirectory() as tmp:
            a, p = Path(tmp) / "budget_audit.csv", Path(tmp) / "per_epoch.csv"
            write_csv(a, audit)
            write_csv(p, pairs)
            result = brief(analyze(a, p))
            d = result["selected_redshifts"][0]["mean_rising_minus_falling"]
            self.assertAlmostEqual(d["pc_volume_from_ledger"], .05)
            self.assertAlmostEqual(d["es_mass_from_counts"], -.31)
            self.assertAlmostEqual(d["escaped"], .10)
            self.assertEqual(result["opposite_volume_ordering_seed_epochs"]["matched"], 1)
            pairs[0]["delta_pc_xHI_mass"] = .13
            write_csv(p, pairs)
            with self.assertRaisesRegex(ValueError, "differs from audit"):
                analyze(a, p)
            audit[0]["pc_unresolved_photons"] = 0
            write_csv(a, audit)
            with self.assertRaisesRegex(ValueError, "inventory failed"):
                analyze(a, p)


if __name__ == "__main__":
    unittest.main()
