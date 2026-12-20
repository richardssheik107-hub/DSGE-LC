import copy
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import toll_equivalence as t


class TestTollEquivalence(unittest.TestCase):
    def test_cost_transform_and_capture(self):
        case = dict(processing=.5, routing=1.)
        alt = t.transform(case, .75)
        self.assertEqual(case, dict(processing=.5, routing=1.))
        self.assertAlmostEqual(alt["routing"], 4/9)
        for captured in (0., .28, 1.):
            other = t.coverage(.5, .75, captured)
            self.assertAlmostEqual(.5*(1-captured), .75*(1-other))
        with self.assertRaises(ValueError):
            t.coverage(.75, .5, 0.)
        with self.assertRaises(ValueError):
            t.transform(case, 0.)

    def test_ratio_with_common_signs_against_exhaustive_paths(self):
        x, q = 1., 3.
        dx = np.array([[.03,-.01], [.005,.04], [-.05,.06], [.02,.001]])
        dq = np.array([[.1,-.04], [.04,.1], [.1,.05], [-.1,.03]])
        for window in (1, 2, 3, 4):
            ratios = {}
            for signs in product((-1, 1), repeat=8):
                eps = np.reshape(signs, (4,2))
                def value(base, v):
                    return sum(base+(v[:4-i]*eps[i:]).sum() for i in range(window))
                ratios["".join("+" if s>0 else "-" for s in signs)] = value(x, dx)/value(q, dq)
            result = t.endpoints(x, q, dx, dq, window)
            for (ratio, witness), target in zip(result, (min(ratios.values()), max(ratios.values()))):
                self.assertAlmostEqual(target, ratio)
                self.assertAlmostEqual(ratios[witness], ratio)
        with self.assertRaises(ValueError):
            t.endpoints(x, q, dx, dq*100, 3)

    def test_equal_shocks_cancel(self):
        for r, _ in t.endpoints(1, 2, [[.1],[.2]], [[.2],[.4]], 2):
            self.assertAlmostEqual(r, .5)

    def test_keep_same_design_across_years(self):
        def row(lo, hi):
            return dict(support=dict(lower=dict(q=1,new=lo), upper=dict(q=1,new=hi), minimum=.2))
        data = dict(early_high=.1, fees_low=50., late_high=100., prior_total=25., prior_gross=5.)
        ans = t.envelope(data, [row(.1,.2),row(.4,.6)], True)
        self.assertAlmostEqual(ans["max_ratio_change"], 2.)
        self.assertAlmostEqual(ans["gap_if_all_past"], 5.)
        self.assertAlmostEqual(ans["gap_if_past_toll"], 25.)

    def test_firm_mapping_and_checks(self):
        rec = t.validate(t.read(t.OUT))
        s = rec["summary"]
        self.assertAlmostEqual(s["buyer"]["2025-11"]["sales"], 360/660)
        self.assertAlmostEqual(s["buyer"]["2025-11"]["production"], 360/637)
        self.assertAlmostEqual(s["buyer"]["whole"]["sales"], 504.9/1274.9)
        self.assertEqual(s["broad45"]["count"], 45)
        self.assertEqual(s["positive16"]["count"], 16)
        self.assertGreater(s["broad45"]["gap_if_all_past"], 14.)
        self.assertGreater(s["firm"]["late_low"], .414)
        for v in s["local"].values():
            self.assertGreater(v["late_tau_min"], 1.)
            self.assertLess(v["early_tau_max"], .21)
            self.assertLess(v["yongshan"]["inclusion_max"]["0.5"], 0)
            self.assertLess(v["yongshan"]["inclusion_max"]["1.0"], 1)
        damaged = copy.deepcopy(rec)
        damaged["experiments"][0]["trials"][2]["routing"] = 1.
        with self.assertRaises(ValueError):
            t.validate(damaged)


if __name__ == "__main__":
    unittest.main()
