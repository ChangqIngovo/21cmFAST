"""Independent Fourier-mode and crossing checks for budget-matched comparisons."""
import unittest

import numpy as np

from .spectra import METHODS, SLOPES, match_histories, match_history, spectra


class SpectraTests(unittest.TestCase):
    def test_counts_and_normalization_against_full_complex_fft(self):
        rng = np.random.default_rng(209)
        for n in (7, 8):
            box = 30.
            xhi = rng.uniform(size=(n, n, n))
            density = rng.uniform(.2, 1.8, size=xhi.shape)
            result = spectra(xhi, density, box)
            b = xhi*density
            power = np.abs(np.fft.fftn(b - b.mean()))**2 * box**3/n**6
            frequencies = 2*np.pi*np.fft.fftfreq(n, box/n)
            kx, ky, kz = np.meshgrid(frequencies, frequencies, frequencies, indexing="ij")
            k = np.sqrt(kx*kx + ky*ky + kz*kz)
            good = (k > 0) & (k <= np.pi*n/box + 1e-13)
            labels = np.floor(k / (2*np.pi/box) + .5).astype(int)
            for i, shell in enumerate(np.unique(labels[good])):
                mask = good & (labels == shell)
                self.assertEqual(result["modes"][i], np.count_nonzero(mask))
                kmean = k[mask].mean()
                self.assertAlmostEqual(result["k_cMpc_inv"][i], kmean)
                self.assertAlmostEqual(result["delta2_B"][i],
                                       kmean**3*power[mask].mean()/(2*np.pi**2))
                if result["primary_shell"][i]:
                    self.assertLessEqual(k[mask].max(), np.pi*n/(2*box) + 1e-13)
            self.assertEqual(sum(result["modes"]), np.count_nonzero(good))
            self.assertAlmostEqual(result["xhi_volume"], xhi.mean())
            self.assertAlmostEqual(result["k_nyquist"], np.pi*n/box)

    def test_matching_interpolates_each_power_before_ratio(self):
        rnd = np.random.default_rng(4)
        density = rnd.uniform(.5, 1.5, size=(8, 8, 8))
        history = lambda a, b: [(8., spectra(np.full(density.shape, a), density)),
                                (7., spectra(np.full(density.shape, b), density))]
        xf = {"ES": (.75, .25), "PC": (.875, .375)}
        histories = {(s, m): history(*(xf[m] if s == "falling" else (.75, .5)))
                     for s in SLOPES for m in METHODS}
        rows = match_histories(histories, [.5, .1])
        row = rows[0]
        self.assertEqual(row["falling_ES_status"], "interpolated")
        self.assertEqual(row["falling_ES_z_at_xhi"], 7.5)
        self.assertEqual(row["falling_PC_z_at_xhi"], 7.25)
        self.assertEqual(row["rising_ES_status"], "exact")
        es = (.75**2 + .25**2)/2
        pc = .25*.875**2 + .75*.375**2
        self.assertAlmostEqual(row["falling_PC_over_ES"], pc/es)
        self.assertAlmostEqual(row["ES_rising_over_falling"], .5**2/es)
        self.assertAlmostEqual(row["falling_PC_delta2_B"], .25*row["falling_PC_delta2_B_earlier"]
                               + .75*row["falling_PC_delta2_B_later"])
        self.assertIsNone(rows[-1]["falling_PC_over_ES"])
        self.assertEqual(rows[-1]["falling_PC_status"], "unbracketed")
        self.assertTrue(all(r.keys() == row.keys() for r in rows))

    def test_multiple_crossings_plateau_and_zero_power(self):
        field = np.ones((4, 4, 4))
        def history(fractions):
            return [(9.-i, spectra(field*x, field)) for i, x in enumerate(fractions)]
        for fractions in [(.75, .5, .5, .25), (.9, .1, .7, .2)]:
            self.assertEqual(match_history(history(fractions), .5)["status"], "multiple_crossings")
        same = {(s, m): history((.75, .25)) for s in SLOPES for m in METHODS}
        for row in match_histories(same, [.5]):
            self.assertEqual(row["falling_ES_delta2_B"], 0.)
            self.assertIsNone(row["falling_PC_over_ES"])
        duplicated = history((.75,)) * 2
        with self.assertRaisesRegex(ValueError, "unique"):
            match_history(duplicated, .5)

    def test_geometry_mismatch(self):
        data = [(8., spectra(np.ones((4,)*3), np.ones((4,)*3))),
                (7., spectra(np.zeros((6,)*3), np.ones((6,)*3)))]
        with self.assertRaisesRegex(ValueError, "shells"):
            match_history(data, .5)


if __name__ == "__main__":
    unittest.main()
