"""Analytic variance restrictions, sign orientation and finite samples."""
import itertools
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_bounds as db
from scripts.lc_evidence.record import read


class DispatchBounds(unittest.TestCase):
    def test_independent_variance_mixtures(self):
        rng = np.random.default_rng(233)
        a = rng.normal(size=(17, 4, 3))
        b = rng.normal(size=(17, 4, 3))
        gram = db.omit.gram(a, b, None)
        lower, upper = db.envelope(db.coordinates(gram))
        for w in [*np.eye(3), *np.exp(rng.normal(size=(128, 3))*4)]:
            mix = db.coordinates(np.einsum("k,kij->ij", w, gram))
            self.assertTrue(np.all(mix <= upper+1e-13))
            self.assertTrue(np.all(mix >= lower-1e-13))

    def test_negative_ceiling_is_not_the_least_negative_component(self):
        # Ratio 1 or 4. Shares .8 and .2 of Q variance attain the least overlap .8.
        # The aggregate can be closer to zero than any individual direction.
        gram = np.array([[[r*r, -.5*r, 0, 0], [-.5*r, 1, 0, 0],
                          [0, 0, r*r, -.5*r], [0, 0, -.5*r, 1]] for r in (1, 4, 4)])
        pts = db.coordinates(gram)
        _, upper = db.envelope(pts)
        self.assertAlmostEqual(upper[0], -.4)
        self.assertAlmostEqual(upper[0], db.coordinates(.8*gram[0]+.2*gram[1])[0])
        self.assertGreater(upper[0], max(pts[:, 0]))

    def test_lead_direction_and_gap(self):
        price = np.array([0., 1., -1., 0.])
        output = np.array([0., 0., 1., -1.])
        v = db.metrics(price[None, :], output[None, :])[0]
        self.assertAlmostEqual(v[1], 1)
        self.assertAlmostEqual(v[2], 0)
        self.assertAlmostEqual(v[3], v[0]+v[2])
        a = db.omit.gram(price[:, None], output[:, None], None)[0]
        np.testing.assert_allclose(db.coordinates(a), v, atol=1e-14)
        b = db.omit.gram(np.array([1., 0., -1.])[:, None], np.array([1., 0., -1.])[:, None], 1)
        self.assertEqual(db.coordinates(b[0])[1], 0.)

    def test_cross_products_vs_exhaustive_tiny_shock_tree(self):
        rng = np.random.default_rng(125)
        a, b = rng.normal(size=(2, 5, 2, 3))
        signs = np.array(list(itertools.product([-1., 1.], repeat=6)))
        p, q = [signs@u.reshape(5, -1).T for u in (a, b)]
        exact = np.mean([db.omit.gram(x[:, None], y[:, None], None)[0]
                         for x, y in zip(p, q, strict=True)], axis=0)
        np.testing.assert_allclose(exact, db.omit.gram(a, b, None).sum(axis=0), atol=1e-13)
        # The expected ratio on short histories need not equal the ratio of expected moments.
        self.assertGreater(abs(db.metrics(p, q).mean(axis=0)[0]-db.coordinates(exact)[0]), 1e-4)

    def test_portable_registry_and_regime_exclusions(self):
        v = db.validate(read(db.OUT))
        self.assertEqual([t["n"] for t in v["groups"].values()], [42, 36, 54])
        for k in ("batch", "supported"):
            self.assertLess(v["groups"][k]["upper"][2], 0.)
            self.assertEqual(v["omit"][k]["exceeded"][-1], 34)
        self.assertGreater(v["finite"]["R44"][-1]["crossed"], 0)
        v["cases"][42+44]["group"] = "supported"
        with self.assertRaises(ValueError):
            db.validate(v)
        v = read(db.OUT)
        v["cases"][9]["points"][0][1] *= -1
        with self.assertRaises(ValueError):
            db.validate(v)


if __name__ == "__main__":
    unittest.main()
