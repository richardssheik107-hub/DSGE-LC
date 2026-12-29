"""Synthetic checks only, with explicit enumeration of two dated outcomes."""
import unittest

import numpy as np

from scripts.lc_evidence.dispatch_dependence_check import verify_energy


def examples(n, d):
    rng = np.random.default_rng(811)
    x = rng.normal(size=(n, 8, 8, 2, d))
    x[:, :, :, 0] = x[:, :, :1, 0].copy()
    return x, rng.normal(size=(2, d))


def direct(x, y, independent):
    draws = []
    for parent in x:
        for i in range(8):
            for j in (range(8) if independent else [i]):
                for k in range(8):
                    draws.append(np.r_[parent[i, 0, 0], parent[j, k, 1]])
    points = np.array(draws)
    distance = np.linalg.norm(points - y.ravel(), axis=1).mean()
    spread = np.mean([np.linalg.norm(points - row, axis=1).mean() for row in points])
    return np.array([distance, spread / 2])


class DependenceCheck(unittest.TestCase):
    def test_both_laws_match_direct_enumeration(self):
        for d in (1, 2, 4):
            x, y = examples(2, d)
            x.setflags(write=False)
            for product in (True, False):
                with self.subTest(d=d, product=product):
                    np.testing.assert_allclose(verify_energy(x, y, product),
                                               direct(x, y, product), atol=1e-12, rtol=0)

    def test_parent_mixture_includes_cross_terms_and_self_draws(self):
        # Three distinct deterministic parents span more than one pair block.
        x = np.zeros((3, 8, 8, 2, 1))
        x[:, :, :, :, 0] = np.array([[0, 0], [3, 4], [6, 8]])[:, None, None, :]
        for independent in (False, True):
            np.testing.assert_allclose(verify_energy(x, np.zeros((2, 1)), independent),
                                       [5., 20./9.], atol=1e-14, rtol=0)

    def test_relabel_endpoint_only_preserves_product(self):
        x = np.zeros((1, 8, 8, 2, 1))
        x[:, 4:] = 1.
        y = np.zeros((2, 1))
        z = x.copy()
        z[:, :, :, 1] = x[:, ::-1, :, 1]
        np.testing.assert_allclose(verify_energy(x, y, True), verify_energy(z, y, True))
        self.assertGreater(verify_energy(z, y, False)[0], verify_energy(x, y, False)[0])

    def test_reject_malformed_or_anticipating_draws(self):
        x, y = examples(1, 2)
        with self.assertRaises(TypeError):
            verify_energy(x, y, 1)
        for bad_x, bad_y in ((x[:, :7], y), (x[:0], y), (x, y[0]), (x, y * np.nan)):
            with self.assertRaises(ValueError):
                verify_energy(bad_x, bad_y, False)
        x[0, 2, 5, 0, 0] += 0.01
        with self.assertRaisesRegex(ValueError, "second innovation"):
            verify_energy(x, y, True)


if __name__ == "__main__":
    unittest.main()
