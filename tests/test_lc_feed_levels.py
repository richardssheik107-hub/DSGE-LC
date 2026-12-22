"""Audit levels and the within-window signal restriction without the whitening solver."""
import unittest
import numpy as np

from scripts.lc_evidence import feed_centering as ce
from scripts.lc_evidence.record import read


class DateChecks(unittest.TestCase):
    def test_added_targets(self):
        v = ce.lev.validate(read(ce.lev.OUT))
        for w in ce.qa.PERIODS:
            samples = [r["windows"][w][s] for r in v["cases"].values() for s in ce.qa.SOURCES]
            self.assertGreater(min(d["lead"]["verified_lower"] for d in samples), .30)
            self.assertGreater(min(d["expanded"]["verified_lower"] for d in samples), .33)
            for d in samples:
                for test in d.values():
                    self.assertLessEqual(test["solution"]["value"]-test["verified_lower"], 4.e-7)

    def test_projection(self):
        # Stack independent arrivals at dates 1 ... n-1, then optionally at date 0.
        # Eliminate the initial arrival's extra terminal coefficient with least squares.
        for n in (3, 5, 11, 15):
            M = np.eye(n) - 1./n
            ee = np.eye(n)
            for first in (False, True):
                rows, y = [], []
                for j in range(0 if first else 1, n):
                    G = np.zeros((n, n))
                    G[j:] = np.eye(n)[:n-j]
                    rows.append(M @ G)
                    y.append(ee[:, j-1] if j else np.zeros(n))
                A, v = np.vstack(rows), np.concatenate(y)
                coef = np.linalg.lstsq(A, v, rcond=None)[0]
                self.assertAlmostEqual(np.linalg.norm(A @ coef)/np.sqrt(n-1), ce.bound(n, first))

    def test_single_history_is_not_an_expectation(self):
        v = ce.validate(read(ce.OUT))
        self.assertGreater(v["data"]["short"]["tenth"], v["data"]["short"]["bound"])
        self.assertLess(v["data"]["extended"]["tenth"], v["data"]["extended"]["bound"])
        for sub in v["cases"].values():
            for w, q in sub.items():
                self.assertGreater(q["beyond"], 0)
                self.assertLess(abs(q["pooled"]), v["data"][w]["bound"])
        x = np.array([1., 3., 2., 6.])
        self.assertAlmostEqual(ce.measure(x, -x), 1.)
        self.assertAlmostEqual(ce.measure(x, 4*x), -1.)


if __name__ == "__main__":
    unittest.main()
