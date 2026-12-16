import unittest
from math import exp, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from scripts.lc_evidence import sign_maps as rules
from scripts.lc_evidence import signs


class SignScores(unittest.TestCase):
    def test_direct_integration(self):
        for r in [-0.975, -0.5, 0.0, 0.81, 0.982]:
            for a, b in [(0.01, 0.01), (0.2, -0.1), (-1.4, -0.9), (1.5, -0.28)]:
                direct = quad(
                    lambda t, r=r, b=b: (
                        exp(-t * t / 2) * ndtr((b - r * t) / sqrt(1 - r * r)) / sqrt(2 * pi)
                    ),
                    -np.inf,
                    a,
                    epsabs=2e-14,
                    epsrel=1e-12,
                )[0]
                result = rules.bivariate(np.array([a]), b, r, 64)
                self.assertAlmostEqual(float(result[0]), direct, places=11)

    def test_singular_and_no_data(self):
        z = np.array([0.3, 0.3])
        v = rules.bivariate(z, -z, np.array([-1.0, 1.0]))
        np.testing.assert_allclose(v, [0.0, ndtr(-0.3)], atol=1e-14)
        np.testing.assert_allclose(rules.evaluate([], None, None, 0)[0][0], [0.5, 0.5, 0.25, 0.5, 0.5])

    def test_oracle_under_white_noise(self):
        z = rules.LABELS.T * np.array([0.4, 1.2])[:, None]
        v = rules.oracle(z)
        np.testing.assert_allclose(v, np.broadcast_to(ndtr([0.4, 1.2]), v.shape))
        m = np.zeros((2, 280))
        m[:, :2] = np.diag([0.4, 1.2])
        m[:, -2:] = np.eye(2)
        res, *_ = rules.evaluate(z, np.eye(2), m, 0)
        np.testing.assert_allclose(res[:, [0, 1]], res[:, [3, 4]])
        np.testing.assert_allclose(res[:, 2], res[:, 0] * res[:, 1])

    def test_calendar(self):
        a = np.zeros((4, 35, 280))
        z = np.zeros((4, 35, 6))
        for code, n in [("PQBM", 116), ("complete_M", 123), ("PQ", 68), ("PQB", 89)]:
            ends = rules.design(code, a, z)[0]
            self.assertEqual(len(ends), n)
            self.assertEqual((int(ends.min()), int(ends.max())), (1, 34))
        # A known g uses the identical observed spot, so both uncertainty
        # and mean contributions must be residualized in the same way.
        u = np.random.default_rng(15).standard_normal((4, 35, 28))
        y = rules.design("PQBM", a, u)[1]
        y0 = rules.design("unit_M", a, u)[1]
        np.testing.assert_allclose(y[-27:] - y0[-27:], 0.5 * rules.fs.DATES["M"] @ u[0], atol=1e-14)

    def test_audit(self):
        r = signs.verify()
        self.assertFalse(r["real_estimation"])
        self.assertEqual(r["states"], 117600)
        self.assertEqual(r["evaluations"], 112)
