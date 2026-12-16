from unittest import TestCase

import numpy as np

from scripts.lc_evidence import technology as t


class AlternativeRates(TestCase):
    def test_additive(self):
        q = np.array([[1.0, 2.0, 3.0, 4.0], [3.0, 2.0, 1.0, 4.0]])
        r = t.gap_share(q, np.zeros(4), np.ones(4))
        self.assertAlmostEqual(sum(r.values()), 1.0)
        self.assertAlmostEqual(r["ordinary"], 0.4)
        d = t.factors()
        self.assertEqual(d["survey"].tolist(), [0.25, 0.42, 0.25, 0.43])
        self.assertTrue(np.all(d["issuer_low"] < d["issuer_high"]))

    def test_same_information(self):
        r = t.verify()
        self.assertAlmostEqual(sum(r["contributions"]["book"].values()), 1.0)
        self.assertGreater(r["contributions"]["book"]["LFP"], 0.52)
        self.assertLess(r["contributions"]["book"]["LFP"], 0.53)
        data = t.feed.subset(r["summary"], window="book", case="survey")
        self.assertEqual([x["includes_zero"] for x in data], [0, 0, 4, 0, 4])
        for item in r["intervals"]:
            for field in ["permissive", "restrictive"]:
                a = item[field]
                self.assertTrue(a is None or 0 <= a[0] <= a[1] < 1)
        self.assertFalse(r["current_national_coefficients"] or r["shock_effects"])
