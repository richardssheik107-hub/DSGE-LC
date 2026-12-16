import unittest

import numpy as np

from scripts.lc_evidence import collocate, projection, rational


class ProjectionTests(unittest.TestCase):
    def test_risk_slice_and_common_denominator(self):
        js = rational.js
        rng = np.random.default_rng(67295)
        a = [rng.normal(size=(1, len(js.indices(d)))) for d in range(1, 5)]
        z = rng.uniform(-0.2, 0.2, size=(12, js.DIM))
        z[:, -1] = 1
        for k in [0, 2, 4]:
            y = rational.coefficient(a, 0, 4 - k, k)
            direct = 0.0
            for i, coef in enumerate(a, 1):
                keys = js.indices(i)
                match = (keys == 13).sum(axis=1) == k
                direct += np.prod(z[:, keys[match]], axis=-1) @ coef[0, match]
            got = np.prod(z[:, js.indices(4)], axis=-1) @ rational.pack(y, 4)
            np.testing.assert_allclose(direct, got, atol=1e-13)

    def test_order_preserved(self):
        js = rational.js
        p = js.Series.constant(5, 0)
        p.v[1:4] = [0.02, -0.5, 0.15]
        b = 1 + p + p * p
        for n in [1, 3, 5, 7]:
            q = b**n
            np.testing.assert_allclose((p * q * q ** (-1)).v, p.v, atol=2e-14)

    def test_candidate_identity_and_limits(self):
        r = projection.verify()
        self.assertFalse(r["policy_selector"])
        self.assertFalse(r["validation_claim"])
        self.assertFalse(r["policy"]["online_corrections"])
        self.assertEqual(r["policy"]["training_histories"], 0)
        self.assertLess(r["policy"]["relative_jacobian"], 1e-10)
        self.assertEqual(r["policy"]["jacobian_steps"], list(collocate.H))
        self.assertEqual(r["policy"]["parent"]["powers"], list(rational.POWERS))
        self.assertEqual(set(r["charts"]), set(r["design"]["centers"]))
        for v in r["profiles"].values():
            self.assertLessEqual(v["domain_failures"] + v["passed"], v["n"])
