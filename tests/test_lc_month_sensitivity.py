"""Independent checks for calendar sensitivity and finite-mixture bounds."""
import copy
import unittest

import numpy as np

from scripts.lc_evidence import month_sensitivity as ms
from scripts.lc_evidence import month_sensitivity_replay as replay

geo = ms.geo


class MonthSensitivity(unittest.TestCase):
    def test_keep_ages(self):
        rng = np.random.default_rng(33367)
        raw = rng.normal(size=(69, 13, 52))
        raw[:, :, 3] = 0.
        z = geo.responses(raw)
        other = replay.alternative(raw)
        for n, omit in other:
            np.testing.assert_allclose(geo.moments(z, n, omit), other[n, omit], rtol=1.e-11, atol=1.e-11)
        for n, omit in [(11, (3, 4)), (15, (4,)), (15, (10, 11))]:
            matrix = geo.moments(z, n, omit)
            # Rebuild every dated impulse, retaining arrivals inside the gap.
            for j, column, scale in [(0, 0, 1.), (3, 4, .01), (50, 51, .01)]:
                total = np.zeros((4, 4))
                t = np.array([i+53 for i in range(n) if i not in omit])
                for start in range(69):
                    panel = np.zeros((69, 13))
                    panel[start:] = scale*raw[:69-start, :, column]
                    changes = panel[t]-panel[t-1]
                    total += np.cov([changes[:, 0], changes[:, 1], changes[:, 11]-changes[:, 10],
                                     panel[t, 4]-panel[t, 0]])
                expected = total[[0, 1, 2, 0, 0], [0, 1, 2, 1, 3]]
                np.testing.assert_allclose(matrix[j], expected, rtol=1.e-11, atol=1.e-12)
        raw[:, :, 3] = 1.
        with self.assertRaises(ValueError):
            geo.responses(raw)

    def test_masks(self):
        for n in [11, 15]:
            derived = [tuple(j for j in range(n) if i in (j, j+1)) for i in range(n+1)]
            self.assertEqual(set(geo.masks(n)), set([()]+[(i,) for i in range(n)]+derived))
            self.assertEqual(len(geo.masks(n)), 2*n)
            for mask in geo.masks(n):
                self.assertEqual(geo.kept(n, mask), sorted(set(range(n))-set(mask)))
                self.assertIn(tuple(j for j in mask if j < 11), geo.masks(11))
        self.assertEqual(ms.key(15, (10, 11))["label"], "2025-04")
        self.assertEqual(ms.key(11, (10,))["label"], "2025-04")
        with self.assertRaises(ValueError):
            geo.kept(11, (0, 2))

    def test_days(self):
        rng = np.random.default_rng(2495813)
        days = np.array([31, 30, 31, 31, 30, 31, 30, 31, 31, 28, 31, 30, 31, 30, 31, 31])
        level = np.exp(rng.normal(size=16))*days
        data = dict(p=rng.normal(size=(15, 10)), q=np.diff(np.log(level)), d=np.diff(np.log(days)),
                    r=rng.normal(size=15), b=rng.normal(size=(15, 10)))
        keep = [i for i in range(15) if i != 8]
        m, a, b = [ms.sample(data, 15, (8,), 2, f) for f in ms.FLOWS]
        rate = np.diff(np.log(level/days))[keep]
        self.assertAlmostEqual(a["q_sd"], rate.std(ddof=1))
        self.assertAlmostEqual(a["pq"], np.corrcoef(rate, data["p"][keep, 1])[0, 1])
        self.assertAlmostEqual(m["Hr"], a["Hr"])
        self.assertAlmostEqual(m["q_sd"]**2, a["q_sd"]**2+a["days_sd"]**2+2*a["q_days_cov"])
        self.assertAlmostEqual(a["Hq"]**2, a["latent2"])
        self.assertAlmostEqual(b["Hq"]**2, b["latent2"]+(b["days_sd"]/b["p_sd"])**2)
        shares = ms.contributions(data, 2, "monthly")
        for name in ("p", "q", "r"):
            self.assertAlmostEqual(sum(shares[name]), 1.)

    def test_competing_signs(self):
        # q=1 admits only columns 0 and 1. Their relative scale fixes their mix.
        h = np.array([[1., 1., 1., .6, -.4], [1., 1., 3., -.4, .6], [1., 4., 2., .9, .9]])
        target = (1., 2., 1.)
        cert, z = geo.supports(h, target)
        self.assertAlmostEqual(z["q"], .6)
        self.assertAlmostEqual(z["qr"], .1)
        self.assertAlmostEqual(z["joint"], .1)
        _, yes = geo.supports(h, target, rho=.1)
        self.assertAlmostEqual(yes["matched"], .1)
        _, no = geo.supports(h, target, rho=.1002)
        self.assertIsNone(no["matched"])
        bad = copy.deepcopy(cert)
        bad["joint"]["w"] = [[0, 1.]]
        with self.assertRaises(ValueError):
            geo.verify(h, target, bad)
        _, z = geo.supports(h, (1., 1., 1.))
        self.assertGreater(z["qr"], 0.)
        self.assertLess(z["joint"], 0.)
        # Literal monthly convention, 1 stochastic variance unit, additional .25 day variance.
        _, z = geo.supports(h, (1., 2., 1.25**.5))
        self.assertAlmostEqual(z["qr"], .1/(1.25**.5))

    def test_infeasible_scale(self):
        h = np.array([[1., 1., 1., .4, -.4], [1., 2., 2., -.2, .6]])
        for target, key in [((.7, 1., 1.), "q"), ((1.4, 1.7, 1.2), "qr")]:
            cert, z = geo.supports(h, target)
            self.assertIsNone(z[key])
            self.assertIsNone(z["joint"])
            cert[key]["separator"] = [[0, 1.]]
            with self.assertRaises(ValueError):
                geo.verify(h, target, cert)
        t = geo.thresholds(h)
        self.assertAlmostEqual(t["cap"]["upper"], 1.+2./3)
        self.assertAlmostEqual(-t["floor"]["upper"], 1.4)

    def test_transfer(self):
        rng = np.random.default_rng(3622)
        a, b = np.exp(rng.normal(size=(2, 12, 3)))
        bands, _ = geo.cross(a, b)
        weights = rng.exponential(size=(100, 12))
        p, q, r = np.sqrt((weights@a)/(weights@b)).T
        for k, v in zip(ms.TRANSFER, (p, q, r, q/p, r/p)):
            self.assertGreaterEqual(min(v), bands[k][0])
            self.assertLessEqual(max(v), bands[k][1])

    def test_portable(self):
        record = ms.validate(ms.read(ms.OUT))
        record["windows"]["short"]["monthly"]["whole"][0]["Hq"] += .1
        with self.assertRaises(ValueError):
            ms.validate(record)


if __name__ == "__main__":
    unittest.main()
