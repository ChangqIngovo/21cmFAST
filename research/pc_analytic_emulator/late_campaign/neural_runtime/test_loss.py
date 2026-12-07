import unittest

import numpy as np

from . import loss


class TestNeuralLoss(unittest.TestCase):
    def test_joint_directional_derivative(self):
        rng = np.random.default_rng(771)
        for n in (13, 16):
            cap = np.exp(rng.normal(0., .4, (n,)*3))
            truth = rng.uniform(.01, .99, cap.shape)
            pred = .38*truth + .04*rng.random(truth.shape)
            # Include the constant mode to exercise the derivative through the predicted mean.
            direction = .13 + .1*rng.normal(size=truth.shape)
            for fn in (loss.power_loss_and_grad, loss.loss_and_grad):
                value, grad = fn(pred, truth, cap)
                self.assertGreater(value, 0.)
                eps = 1.e-5
                plus, _ = fn(pred + eps*direction, truth, cap)
                minus, _ = fn(pred - eps*direction, truth, cap)
                np.testing.assert_allclose(np.sum(grad*direction), (plus-minus)/(2.*eps),
                                           rtol=8.e-7, atol=8.e-10)

    def test_matches_full_complex_fft(self):
        rng = np.random.default_rng(14)
        n = 32
        shape = (n,)*3
        cap = np.exp(rng.normal(0., .25, shape))
        truth, pred = rng.uniform(.05, .9, shape), rng.uniform(.05, .6, shape)
        p, t = (field*cap/cap.mean() for field in (pred, truth))
        # Full fftn counts both halves explicitly and shares no indexing logic with the real FFT implementation.
        k = np.fft.fftfreq(n)*n
        r = np.sqrt(k[:, None, None]**2 + k[None, :, None]**2 + k[None, None, :]**2)
        pf, tf = (abs(np.fft.fftn(b, norm="ortho"))**2 for b in (p, t))
        expected = []
        for j in range(1, 9):
            mask = (r < 8) & (np.floor(r+.5) == j)
            a, b = pf[mask].mean(), tf[mask].mean()
            floor = 1.e-12 + .01*b
            mean_factor = (t.mean()**2+1.e-12)/(p.mean()**2+1.e-12)
            for estimate in (a, a*mean_factor):
                e = np.log((estimate+floor)/(b+floor))
                expected.append(np.hypot(1., e)-1.)
        actual, _ = loss.power_loss_and_grad(pred, truth, cap, box_len=256.)
        self.assertAlmostEqual(actual, np.mean(expected), places=14)

    def test_exact_fields_and_undefined_spectra(self):
        x = np.linspace(.05, .95, 12**3).reshape((12,)*3)
        for truth, pred in ((x,x), (np.zeros_like(x), x), (np.full_like(x, .5), x)):
            value, grad = loss.power_loss_and_grad(pred, truth, np.ones_like(x))
            self.assertEqual(value, 0.)
            np.testing.assert_array_equal(grad, np.zeros_like(x))
        v, g = loss.loss_and_grad(x, np.zeros_like(x), np.ones_like(x))
        self.assertGreater(v, 0.)
        self.assertTrue(np.all(g > 0.))


if __name__ == "__main__":
    unittest.main()
