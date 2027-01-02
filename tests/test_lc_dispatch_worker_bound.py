"""Synthetic checks only. Do not require archive access."""

import math
import unittest

import numpy as np
from scipy.optimize import brentq

from scripts.lc_evidence.dispatch_worker_bound import certify


def static_mass(f, x, o, spot, surcharge, qprod, e):
    # Independent wage solution from the primitive CES and input conditions.
    r = (spot + surcharge) * f / 0.15

    def index(w):
        nd = 0.6 * r / w
        pb = r / (1.8 * nd**0.6 * f**0.15 * x**0.1)
        return (1 - o) * (w / 1.5) ** (-0.5) + o * pb ** (-0.5)

    w = brentq(lambda v: index(v) - 1 + e, 1e-5, 1e4)
    nd = 0.6 * r / w
    pb = r / (1.8 * nd**0.6 * f**0.15 * x**0.1)
    yb = r / pb
    output = yb * pb**1.5 / o
    n0 = (1 - o) * (w / 1.5) ** (-1.5) * output / 1.5
    return (n0 + nd + qprod / 5) / (w + e)


class TestWorkerBound(unittest.TestCase):
    def setUp(self):
        self.a = ([0.15, 0.12], [0.095, 0.12], [0.38, 0.42], [0.36, 0.64])

    def test_tight_identical_states(self):
        f, x, o, p = 0.18, 0.10, 0.4, 0.55
        mass = static_mass(f, x, o, p, 0.0, 0.0, 0.0) * 0.99
        r = certify([f], [x], [o], [1.0], 1.0, mass, p, tol=0, quote_slack=0)
        self.assertAlmostEqual(float(r.mass_floor), mass, places=11)
        self.assertAlmostEqual(float(r.quote_ceiling), p, places=11)

    def test_traded_asset_restriction(self):
        low = certify(*self.a, 1.0, 0.95, 0.1)
        high = certify(*self.a, 1.0, 0.95, 2.0)
        self.assertLess(low.gap, 0)
        self.assertGreater(high.gap, 0)
        self.assertLess(float(high.quote_ceiling), 2.0)
        self.assertGreater(float(low.quote_ceiling), 0.1)

    def test_twin_invariance(self):
        r = certify(*self.a, 1.0, 0.98, 0.6)
        s = certify(
            *(np.repeat(v, 2) for v in self.a),
            1.0,
            0.98,
            0.6,
            contacts=np.repeat(r.contacts, 2),
        )
        self.assertEqual(r.mass_floor, s.mass_floor)
        self.assertEqual(r.slope, s.slope)

    def test_different_financial_weights(self):
        r = certify(*self.a, 1.0, 0.98, 0.6)
        s = certify(*self.a[:3], self.a[3][::-1], 1.0, 0.98, 0.6)
        self.assertGreater(abs(float(r.gap - s.gap)), 0.001)

    def test_support_with_reassigned_prices_and_labor(self):
        rng = np.random.default_rng(1036)
        for _ in range(20):
            f, x, o, p, a = (
                rng.uniform(lo, hi, size=5)
                for lo, hi in (
                    (0.08, 0.24),
                    (0.04, 0.12),
                    (0.25, 0.6),
                    (0.1, 1.3),
                    (0.1, 1.0),
                )
            )
            e = 1.0e-8
            spot = a @ p / a.sum()
            data = list(zip(f, x, o, p, strict=True))
            for extra, Q in [(0.0, 0.0), (0.02, 0.15)]:
                mean = 0.99 * sum(static_mass(*z, extra, Q, e) for z in data) / 5
                r = certify(f, x, o, a, 1.0, 0.99, spot, tol=e)
                self.assertLessEqual(float(r.mass_floor), mean + 1.0e-12)
                # A deliberately poor set of contacts must remain conservative.
                u = certify(
                    f,
                    x,
                    o,
                    a,
                    1.0,
                    0.99,
                    spot,
                    tol=e,
                    contacts=[0.2, 1.0, 0.4, 0.8, 1.3],
                )
                self.assertLessEqual(float(u.mass_floor), mean + 1.0e-12)

    def test_invalid(self):
        for x in [0.0, -1.0, math.inf, math.nan]:
            with self.assertRaises(ValueError):
                certify(*self.a, 1.0, 0.95, x)
            with self.assertRaises(ValueError):
                certify(*self.a[:3], [1.0, x], 1.0, 0.95, 0.6)
        with self.assertRaises(ValueError):
            certify(*self.a[:3], [1.0], 1.0, 0.95, 0.6)
        with self.assertRaises(ValueError):
            certify(*self.a, 1.0, 0.95, 0.6, contacts=[0.0, 1.0])
        with self.assertRaises(ValueError):
            certify(self.a[0], [0.1, 0], *self.a[2:], 1.0, 0.95, 0.6)
        with self.assertRaises(ValueError):
            certify(*self.a, 1.0, 0.95, 0.6, tol=-0.1)
