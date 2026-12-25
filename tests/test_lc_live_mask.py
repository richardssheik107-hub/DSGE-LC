"""Public algebra, toy chronology and certificate checks for LC #376."""
import json
import unittest

import numpy as np

from scripts.lc_evidence import live_mask as m, live_mask_audit as a
from scripts.lc_evidence.record import check_hashes, read


class CalendarMasks(unittest.TestCase):
    def setUp(self):
        self.flags = {"H": np.array([i in (3, 4, 8, 11) for i in range(16)])}

    def test_projection_and_block_centering(self):
        x = np.random.default_rng(219).normal(size=(16, 6))
        for mode, df in [("all", 15), ("drop", 11), ("within", 14)]:
            projector = m.projection(self.flags["H"], mode)
            self.assertEqual(projector[1], df)
            key = mode if mode == "all" else mode+"_H"
            b = a.blocks(x, key, self.flags)
            np.testing.assert_allclose(m.empirical(x, projector), b.T@b, atol=1e-13)
            shifted = x + 70*self.flags["H"][:, None]
            if mode != "all":
                np.testing.assert_allclose(m.empirical(shifted, projector), b.T@b, atol=1e-12)
        with self.assertRaises(ValueError):
            m.projection(np.zeros(16), "within")

    def test_drop_after_differencing(self):
        x = np.array([1., 3., 40., 44., 45.])
        active = np.array([False, True, False, False])
        z = m.empirical(np.diff(x)[:, None], m.projection(active, "drop"))
        self.assertAlmostEqual(z[0, 0], np.var([2., 4., 1.], ddof=1))
        self.assertNotAlmostEqual(z[0, 0], np.var(np.diff(np.delete(x, 2)), ddof=1))

    def test_impulse_dates_survive_omitted_links(self):
        rng = np.random.default_rng(72)
        z = dict(W=np.eye(4), M=rng.normal(size=(23, 4)), T=np.eye(4)*.71)
        z["M"][:, 3] = 0
        design = m.cone.design(z, 1, True)
        raw = a.recursions(z)
        for mode in ("drop", "within"):
            p = m.projection(self.flags["H"], mode)
            target = m.coefficients(design, p)
            op = a.blocks(raw, mode+"_H", self.flags).transpose(1, 2, 0, 3).reshape(6, -1, 3)
            # Check the full map, even off-diagonal entries of the shock covariance.
            def kernel(v):
                return np.einsum("ita,jtb->ijab", v, v)
            np.testing.assert_allclose(kernel(target), kernel(op), atol=1e-12)
            v = target.reshape(6, 37, 16, 3)
            self.assertGreater(float(abs(v[:, 24, 5]).max()), 1.e-5)
            if mode == "drop":
                self.assertEqual(abs(v[:, :, self.flags["H"]]).max(), 0.)

    def test_alternative_optimizer_and_witness(self):
        rng = np.random.default_rng(143)
        g = rng.normal(size=(6, 127, 4))
        y = np.eye(6)+np.ones((6, 6))
        row, X, V = m.cone.score(g, y, "core")
        row["fixed"] = m.scale.distance(y, np.einsum("ita,jta->ij", g, g), list(range(6)))
        proof = dict(factor=json.dumps(m.witness(g, y, X).tolist()), dual=json.dumps(V.tolist()))
        report = a.check_witness(g, y, row, proof)
        self.assertLess(report["error"], 1.e-8)
        proof["factor"] = json.dumps(np.zeros_like(X).tolist())
        with self.assertRaises(ValueError):
            a.check_witness(g, y, row, proof)

    def test_certificates_and_no_equality_assumption(self):
        main, audit = read(m.OUT), read(a.OUT)
        check_hashes(main, m.FILES)
        check_hashes(audit, a.FILES)
        self.assertEqual(main["total"], audit["cases"])
        self.assertEqual(audit["cases"], 3*7*5)
        self.assertEqual(audit["simulation_checks"], 5*7*5)
        self.assertEqual({k: len(v) for k, v in main["intervals"].items()}, {"H": 4, "L": 3, "W": 2})
        self.assertLess(audit["max_witness_error"], m.RULE["tolerances"]["witness"])
        self.assertLess(audit["max_sample_error"], m.RULE["tolerances"]["simulation"])
        self.assertLess(audit["max_dual_eigen"], 1.e-8)
        self.assertGreater(audit["min_corrected_floor"], m.RULE["tolerances"]["material"])
        self.assertLessEqual(audit["min_corrected_floor"], main["min_floor"]+1.e-8)
        self.assertEqual(len(main["market"]), 35)
        for row in main["market"]:
            self.assertLessEqual(row["lo"], row["hi"]+1.e-8)
            self.assertLessEqual(row["hi"], row["ind"]+1.e-8)
            self.assertLessEqual(row["ind"], row["fixed"]+1.e-8)
            sim = main["simulation"][row["case"]][row["mask"]]
            self.assertEqual(sim["n"], 2048)
            self.assertLessEqual(0, sim["exceed"])
            self.assertLessEqual(sim["exceed"], sim["n"])
            self.assertEqual(sim["q"], sorted(sim["q"]))


if __name__ == "__main__":
    unittest.main()
