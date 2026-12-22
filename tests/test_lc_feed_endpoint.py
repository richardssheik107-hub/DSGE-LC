import math
import unittest

import numpy as np

from scripts.lc_evidence import feed_endpoint as ep
from scripts.lc_evidence.record import read


class Endpoint(unittest.TestCase):
    def test_rotation(self):
        v = ep.validate(read(ep.OUT))
        for tag in ("real", "nominal"):
            for e in v["windows"]["short"][tag].values():
                self.assertTrue(e["separated"])
                self.assertGreater(min(e["proof"]["separation"]), 0.)
            self.assertFalse(any(x["separated"] for x in v["windows"]["extended"][tag].values()))
        z = v["windows"]["short"]["real"]
        self.assertLess(z["expiry_spot"]["close10"]["correlation"], 0.)
        self.assertGreater(z["vwap"]["close10"]["correlation"], 0.)

    def test_polynomial_for_unequal_quotes(self):
        rng = np.random.default_rng(543267)
        for n in [11, 15, 20]:
            b0, b1, p = rng.normal(size=(3, n))
            c = ep.ce.bound(n, False)
            y = ep.prove(b0, b1, p, c)
            def inner(x, w):
                return (x - x.mean()) @ (w - w.mean())
            den = inner(b0, b0) * inner(p - b0, p - b0)
            for x in np.linspace(0, 1, 29):
                b = (1-x)*b0 + x*b1
                e = p - b
                top = -inner(b, e)
                for name, ref in [("orientation", top / math.sqrt(den)),
                                  ("separation", (top**2 - c**2 * inner(b, b) * inner(e, e)) / den)]:
                    h = y[name]
                    d = len(h)-1
                    val = sum(q*math.comb(d,j)*x**j*(1-x)**(d-j) for j,q in enumerate(h))
                    self.assertAlmostEqual(val, ref, places=11)


if __name__ == "__main__":
    unittest.main()
