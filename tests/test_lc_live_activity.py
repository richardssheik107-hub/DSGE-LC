"""Public algebra and archive checks for #393. No use of private market files."""
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import live_activity as a, live_activity_audit as b
from scripts.lc_evidence.record import check_hashes, digest, read


class ActivityMapping(unittest.TestCase):
    def setUp(self):
        self.q = np.array([[1., 1., 2.], [3., 1., 2.], [2., 4., 3.]])
        self.u = np.array([[.53, .49, .65], [.53, .54, .61], [.55, .49, .6]])
        self.inv = np.array([1., 1.5, 1.2])
        self.days = np.array([31., 28., 31.])
        self.shares = np.array([.4, .3, .3])

    def calc(self, rates):
        return a.history(self.q, rates, self.inv, self.shares, self.days)

    def test_share_mean_and_relative_identity(self):
        q = self.q
        w = a.exposure(q[:-1], q[1:])
        np.testing.assert_allclose(w, b.mean_shares(q[:-1], q[1:]), atol=1e-13)
        np.testing.assert_allclose(a.exposure(q, q), q/q.sum(1)[:, None])
        growth = np.diff(np.log(q), axis=0)
        np.testing.assert_allclose((w*growth).sum(1), np.diff(np.log(q.sum(1))))
        y = self.calc(self.u)
        d = {k: y[:, j] for j, k in enumerate(a.FIELDS)}
        for total, left, right in a.IDENTITIES.values():
            np.testing.assert_allclose(d[total], d[left]+d[right], atol=1e-13)
        np.testing.assert_allclose(d["rate"], np.diff(np.log(q.sum(1)/(q/self.u).sum(1))))
        np.testing.assert_allclose(d["rel_q"], np.diff(np.log(q[:, 0]/q[:, 1:].sum(1))))

    def test_matching_calendar_does_not_improve_error(self):
        toy = np.arange(2*len(a.FIELDS), dtype=float).reshape(2, -1)/100
        x = self.calc(self.u)
        for k, source in a.MATCH.items():
            toy[:, a.FIELDS.index(k)] = toy[:, a.FIELDS.index(source)]
        delta = a.calendar(toy, self.days)-x
        for k, source in a.MATCH.items():
            np.testing.assert_allclose(delta[:, a.FIELDS.index(k)], delta[:, a.FIELDS.index(source)])
        self.assertGreater(abs(x[:, a.FIELDS.index("q_day")]-x[:, a.FIELDS.index("q")]).max(), .09)

    def test_rounding_shared_across_neighboring_links(self):
        midpoint = self.calc(self.u)
        corner = np.array([self.calc(self.u+.005*np.array(mask).reshape(3, 3))
                           for mask in product([-1., 1.], repeat=9)])
        base = np.array([.03, -.06])
        trial = np.array([-.01, .11])
        for k in a.UNCERTAIN:
            j = a.FIELDS.index(k)
            y = corner[:, :, j]
            gain = ((base-y)**2-(trial-y)**2).mean(1)
            out = b.interval(self.q, self.u, self.shares, k, trial, base, midpoint[:, j])
            np.testing.assert_allclose(out, [gain.min(), gain.max()], atol=1e-13)

    def test_no_negative_or_zero_values_and_no_direction_on_ties(self):
        u = self.u.copy()
        u[1, 0] = -.1
        with self.assertRaises(ValueError):
            self.calc(u)
        self.assertEqual(a.agreement(np.array([1., -.4, .3, .1]), np.array([0., -1., -.3, 1e-15])), 1)
        self.assertIsNone(a.correlation(np.ones(14), np.arange(14)))

    def test_four_roles_and_realization_memory(self):
        rng = np.random.default_rng(401)
        f, w = rng.normal(size=(4096, 4, 2))*.1, rng.normal(size=(14, 4, 2))*.1
        sd = [.25, .2]
        a0 = a.weights(f, w, "prior", sd)
        np.testing.assert_allclose(a0, 1/4096)
        d = a.weights(f, w, "demand", sd)
        c = a.weights(f, w, "cost", sd)
        joint = a.weights(f, w, "both", sd)
        np.testing.assert_allclose(joint, d*c/(d*c).sum(1, keepdims=True), atol=1e-14)
        w[:, :2, 0] += .11
        np.testing.assert_allclose(a.weights(f, w, "demand", sd), d)
        w[:, :2, 1] += .11
        self.assertGreater(abs(a.weights(f, w, "cost", sd)-c).max(), 1e-5)

    def test_coverage_and_provenance(self):
        main, alt = read(a.OUT), read(b.OUT)
        check_hashes(main, a.FILES)
        check_hashes(alt, b.FILES)
        for key, sha in a.P["sources"].items():
            self.assertEqual(digest(a.PRIOR[key], True), sha)
        self.assertFalse(main["refit"])
        self.assertEqual((main["trees"], main["endpoints"]), (12, 14))
        self.assertEqual(alt["scenarios"], 12*4*19)
        self.assertEqual(alt["comparisons"], 12*3*19)
        self.assertLess(alt["max_error"], b.P["tolerance"])
        self.assertLess(main["main_error"], a.TOL)
        for role in b.KINDS:
            groups = main["roles"][role]["metrics"]
            for k, row in groups.items():
                self.assertEqual(sum(row["gain"]), 12)
                self.assertEqual(sum(row["move_hits"]), 12)
                self.assertEqual(row["gain"][0], alt["robustness"][role][k]["mse_gain"])
                self.assertLessEqual(row["agreement"][1], 14)
                if k in a.MATCH:
                    np.testing.assert_allclose(row["rmse"], groups[a.MATCH[k]]["rmse"], atol=1e-13)


if __name__ == "__main__":
    unittest.main()
