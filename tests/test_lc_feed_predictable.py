"""Independent chronological check and complete enumeration for two synthetic witnesses."""
import unittest
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.lc_evidence import feed_nested as nd
from scripts.lc_evidence.record import read, rows, require


class Predictable(unittest.TestCase):
    def test_order_and_equal_variance(self):
        v = nd.pr.validate(read(nd.pr.OUT))
        self.assertEqual(len(v["evidence"]), 48)
        for index, spec in v["evidence"].items():
            lo, hi = nd.pr.PLAN["samples"][index.split("/")[0]]
            n = hi-lo
            # Project each innovation column separately on every later measurable quote.
            M = np.eye(n)-1/n
            energy = []
            for j in range(n):
                A, y = M[:, j+1:], M[:, j]
                u = np.linalg.lstsq(A, y, rcond=None)[0]
                energy.append(np.linalg.norm(A@u)**2/(y@y))
            self.assertAlmostEqual(np.sqrt(np.mean(energy)), spec["equal"])
            d = np.asarray(energy) - spec["u"]**2
            self.assertGreaterEqual(d.clip(min=0.).sum()*spec["variance_factor"] + d.clip(max=0.).sum(), -1.e-12)

    def test_two_period_sets(self):
        v = nd.validate(read(nd.OUT))
        self.assertEqual(sum(g["feasible"] for g in v["tests"].values()), 10)
        for key, d in v["tests"].items():
            a, b = d["V"]
            # Put the entire additional variance in each of the four possible dates.
            one_date = [sum((a+b*int(i >= j))/(i*(i+1)) for i in range(11, 15))
                        for j in range(12, 16)]
            self.assertAlmostEqual(max(one_date), d["ceiling"][1])
            self.assertEqual(d["G"][1]**2 <= d["T"][1]*max(one_date), d["feasible"])

    def test_all_signed_news(self):
        src = nd.targets()
        v = read(nd.OUT)
        for key in ("real/close10/vwap", "nominal/settle10/expiry_spot"):
            a, b = src[key]
            prob = nd.problem(a, b)
            u, _ = nd.ff.assess(v["tests"][key]["certificate"], *prob)
            Q, E = nd.witness(a, b, u[:-1])
            self.assertEqual(np.triu(Q[:, :15]).max(), 0.)
            x = (np.arange(2**17)[:, None] >> np.arange(17)) & 1
            q, e = ((2*x - 1) @ mat.T for mat in (Q, E))
            self.assertGreater((q+e).min(), -1)
            for n, r in ((11, a), (15, b)):
                m, k = (z[:, :n]-z[:, :n].mean(1, keepdims=True) for z in (q, e))
                for name, y in [("ee", k*k), ("be", m*k), ("bb", m*m)]:
                    self.assertAlmostEqual(y.sum(1).mean()/(n-1), r[name], places=10)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--local":
        table = rows(Path(sys.argv[2])/"contracts.csv", read(nd.pr.ct.OUT)["local_sha256"]["contracts.csv"])
        for n in (11, 15):
            block = table[5:5+n]
            require(len(block) == n and all(p["expiry"] == q["start"] and p["delivery"] > q["start"]
                    for p, q in zip(block, block[1:])), "Settlement clock")
        print("Verified adjacent dates: 10/10 and 14/14")
    else:
        unittest.main()
