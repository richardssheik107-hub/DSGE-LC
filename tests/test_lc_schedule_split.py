"""Synthetic accounting checks for overlapping release vintages."""
import unittest

import numpy as np

from scripts.lc_evidence import schedule_split as s
from scripts.lc_evidence.record import read


def artificial():
    data = []
    for i in range(12):
        p = i*i/1000
        y = p+np.cos(i)/20
        q = y+np.sin(i)/100
        data.append(dict(month=f"2023-{i+1:02d}", price=np.sin(i+2), book=q,
                         plan=p, miss=y-p, version=q-y, low=p-.02, high=p+.02,
                         ylo=y-.01, yhi=y+.01))
    return data


class ScheduleSplit(unittest.TestCase):
    def test_full_calendar_with_holes(self):
        rows = artificial()
        x, q = [s.center(s.col(rows, key)) for key in ("price", "book")]
        for i in (1, 5, 7):
            del rows[i]["plan"]
        r = s.full(rows, 1)
        self.assertEqual(r["matched"], 8)
        self.assertAlmostEqual(r["total"], x[:-1]@q[1:]/s.norm(x)/s.norm(q))
        self.assertAlmostEqual(r["total"], sum(r["scores"].values())+r["group"]+r["missing"])

    def test_projected_interval(self):
        data = artificial()
        v = s.score(data, "price", mode="cycle", check=True)
        x = s.project(data, "cycle") @ s.col(data, "price")
        for sign, r in zip(x, data):
            r["plan"] += .02 if sign > 0 else -.02
            r["miss"] = r["book"]-r["version"]-r["plan"]
        high = s.score(data, "price", mode="cycle")
        self.assertAlmostEqual(high["scores"]["plan"], v["bounds"]["plan"][1])

    def test_shared_level_is_one_observation(self):
        p = artificial()[:4]
        for r in p:
            for tag in ("actual", "forecast"):
                for lag in ("0", "1"):
                    r[tag+lag], r[tag+lag+"_half"] = 100., 1.
            r.update(plans_change=0., miss_now=0., undo_previous=0., version_levels=r["book"])
        span = s.precision(p, "price")["plans_change"]
        w = s.center(s.col(p, "price"))
        w /= s.norm(w)*s.norm(s.center(s.col(p, "book")))
        values = [w@np.diff(np.log([101 if mask & (1 << j) else 99 for j in range(5)]))
                  for mask in range(32)]
        np.testing.assert_allclose(span, (min(values), max(values)), atol=1e-12)
        p[1]["forecast1"] += 1
        with self.assertRaises(ValueError):
            s.precision(p, "price")

    def test_prior_error_can_cancel_mechanically(self):
        p = [dict(plans_change=t, undo_previous=-t, miss_now=0.) for t in range(5)]
        r = s.reversal(p)
        self.assertEqual(r["next_actual_growth"], 0.)
        self.assertEqual(r["plan_change"], 1.)

    def test_summary_and_coverage(self):
        v = s.validate(read(s.OUT))
        v["extras"]["lag_price"]["split"]["miss"]["means"] += .03
        with self.assertRaises(ValueError):
            s.validate(v)


if __name__ == "__main__":
    unittest.main()
