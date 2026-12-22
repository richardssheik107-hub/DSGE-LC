"""Independent date construction, weak volatility bounds and the full calendar screen."""
import unittest
import numpy as np

from scripts.lc_evidence import feed_event as ev
from scripts.lc_evidence.record import read


class Event(unittest.TestCase):
    def test_calendar(self):
        y = np.random.default_rng(270001).normal(size=(69, 4, 13))
        z = ev.by_date(y)
        check = ev.fr.am.moments(y.transpose(0, 2, 1), (53, 68))
        np.testing.assert_allclose(z.sum(0), check, rtol=1.e-11, atol=1.e-12)
        for month in (64, 66, 67, 68):
            for j in range(4):
                # Build a single realization at the announced date, with zeros beforehand.
                path = np.zeros((69, 13))
                path[month:] = y[:69-month, j]
                d = np.diff(path, axis=0)
                cols = [d[52:67, 0], d[52:67, 1], d[52:67, 2],
                        (path[53:68, 4] - path[53:68, 0]), d[53:68, 0],
                        d[51:66, 0], d[52:67, 11] - d[52:67, 10]]
                h = np.cov(cols)
                v = [*np.diag(h), h[0, 1], h[0, 2], h[0, 3], h[4, 3],
                     h[5, 1], h[1, 2], h[0, 6], h[1, 6]]
                np.testing.assert_allclose(z[month, j], v, rtol=1.e-12, atol=1.e-14)

    def test_event_decomposition(self):
        v = ev.validate(read(ev.OUT))
        self.assertTrue(all(q["two"] > 1.36 for q in v["calendar"]))
        for item in v["cases"].values():
            base = item["results"]["fixed"]["roll"]["value"]
            self.assertGreater(base, 1.3)
            for group in item["results"].values():
                self.assertGreater(group["quote"]["value"], .133)
                self.assertGreater(group["weekly"]["value"], .248)
            for month in list(ev.DATES)[1:]:
                self.assertLess(item["results"][month]["roll"]["value"], 1.e-8)
            self.assertTrue(np.all(np.array(item["extra"]["67"])[:, ev.qa.L] == 0))

    def test_directional_bound(self):
        # Compare the contributions shifted by two arrival dates under arbitrary variances.
        rng = np.random.default_rng(518741)
        paths = rng.normal(size=(69, 5, 13))
        h = paths[:, :, 0]
        paths[:-1, :, 4] = h[1:]
        table = ev.by_date(paths)
        for _ in range(8):
            weights = rng.uniform(.5, 2., (69, 5))
            total = np.einsum("ij,ijk->k", weights, table)
            cap = (weights[2:] / weights[:-2]).max()
            self.assertLessEqual(total[ev.qa.F] - total[ev.qa.B], cap * total[ev.qa.L] + 1.e-10)


if __name__ == "__main__":
    unittest.main()
