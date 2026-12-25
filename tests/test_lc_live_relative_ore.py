"""#408. Portable tests independent of the licensed inputs."""
from math import exp, log
from statistics import fmean, stdev
import unittest

import numpy as np

from scripts.lc_evidence import live_relative_ore as r


class RelativeOre(unittest.TestCase):
    def test_scale_invariance_and_frozen_left_coefficients(self):
        price = [.8, 1.1, .9, 1.4, 1.2, 1.5, 1.6]
        cpi = [1., 1.03, 1.02, 1.04, .99, 1., 1.15]
        signal, s = r.filter_pair(price, cpi, 4, .75)
        scaled, sd = r.filter_pair([z*8.7 for z in price], cpi, 4, .75)
        self.assertAlmostEqual(sd, s)
        np.testing.assert_allclose(signal, scaled, atol=1.e-13, rtol=0.)
        self.assertAlmostEqual(fmean(x[1] for x in signal[:4]), 0.)
        self.assertAlmostEqual(stdev(x[1] for x in signal[:4]), 1.)
        price[-1] *= 200.
        changed, left = r.filter_pair(price, cpi, 4, .75)
        self.assertEqual(s, left)
        self.assertEqual(changed[:-1], signal[:-1])
        self.assertAlmostEqual(changed[-1][0]-signal[-1][0], log(200.))

    def test_standardize_each_leg_first(self):
        row = dict(sc=.4, mica=.25, ore_sc=.1, ore_mica=-.2,
                   sc_z=.5, mica_z=1., ore_sc_z=.25, ore_mica_z=-.75)
        x = r.differences(row)
        self.assertAlmostEqual(x["spread"], .15)
        self.assertAlmostEqual(x["spread_z"], -.5)
        self.assertAlmostEqual(x["common_z"], .75)
        for prefix in ("", "ore_"):
            for suffix in ("", "_z"):
                a, b = x[prefix+"common"+suffix], x[prefix+"spread"+suffix]
                self.assertAlmostEqual(a+b/2, x[prefix+"sc"+suffix])
                self.assertAlmostEqual(a-b/2, x[prefix+"mica"+suffix])

    def test_strict_pre_event_common_days(self):
        common = {f"2024-01-{j:02}": dict(ore_sc=2. if j < 6 else 4., ore_mica=2., sc=j,
                                          mica=1., wind=exp(j*.01)) for j in range(1, 15)}
        common["2024-01-11"]["sc"] = 1.e9
        for dates in (("2024-01-11", "2024-01-13"), ("2024-01-13", "2024-01-11")):
            x = r.before(common, *dates)
            self.assertEqual(x["last"], "2024-01-10")
            self.assertAlmostEqual(x["ore_change"], log(2.))
            self.assertAlmostEqual(x["cost_change"], log(8./3.))
            self.assertAlmostEqual(x["wind"], .05)
        with self.assertRaises(ValueError):
            r.before(common, "2024-01-10", "2024-02-01")

    def test_activity_identity_with_display_precision(self):
        a = dict(sc_t=1., mica_t=1., salt_t=2., sc_pct=25, mica_pct=20, salt_pct=30)
        b = dict(sc_t=2., mica_t=2., salt_t=1., sc_pct=40, mica_pct=20, salt_pct=29)
        x = r.target(a, b)
        self.assertAlmostEqual(x["relative_q"], 0.)
        self.assertAlmostEqual(x["rel_q"], log(2.))
        self.assertAlmostEqual(x["relative_u"], log(40/25))
        self.assertAlmostEqual(x["relative_u"]+x["relative_base"], x["relative_q"])
        for name in ("relative_u", "relative_base", "sc_rate", "rel_rate"):
            self.assertLess(x[name+"_low"], x[name])
            self.assertGreater(x[name+"_high"], x[name])

    def test_zero_gaps_and_moving_omission(self):
        seq = [dict(month=str(i), previous=str(i-1), left=str(i-3), right=str(i-2), dates=None,
                    value=x, news=y) for i, (x, y) in enumerate(zip([1., 0., -2., 1., 1.],
                                                                  [-1., 1., 1., 2., 0.]))]
        item = r.score(seq, "news", "value", "joint_miss")
        self.assertEqual((item["n"], item["valid"], item["inverse"]), (5, 3, 2))
        self.assertEqual(r.incident(seq[4]), {"1", "2", "3", "4"})
        for row in seq:
            row["value"] = 0.
        item = r.score(seq, "news", "value", "joint_miss")
        self.assertIsNone(item["corr"])
        self.assertEqual(item["valid"], 0)

    def test_projection_invariance(self):
        rng = np.random.default_rng(seed=408)
        x, y, u, v = rng.normal(size=(4, 32))
        self.assertAlmostEqual(r.partial(x, y, u, v), r.partial(x+3*u-v, y-u+4*v, u, v))
