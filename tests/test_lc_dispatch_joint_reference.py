"""Public synthetic unit and support checks. No historical inputs."""

import unittest

import numpy as np
from scipy.optimize import linprog

from scripts.lc_evidence import dispatch_joint_reference as d
from scripts.lc_evidence.dispatch_linked_orders import minimum_spot


class JointReference(unittest.TestCase):
    def test_cutoff_one_state(self):
        z = 0.031
        x = [0.3, 1.1, 0.2, 1.3, 0.25, 0.4, 0.3, 0.33]
        g, c, f = d.ledger(*x)
        x[2] -= z
        h, b, j = d.ledger(*x)
        np.testing.assert_allclose(h - g, [z, -0.99 * z])
        np.testing.assert_allclose(c, b)
        np.testing.assert_allclose(j - f, h - g)
        self.assertAlmostEqual((h - g).sum(), 0.01 * z)

    def test_envelope_against_lp(self):
        rng = np.random.default_rng(504)
        for _ in range(32):
            v, j = rng.uniform(0.75, 1.25, 2)
            dc = rng.uniform(-0.2, 0.1)
            _, x, f = d.order_screen(0.3, 1.25, 0.2, v, j, 1.1, dc, 0.45)
            # Free q and s. No current capacity floor or future use condition here.
            lp = linprog(
                [-1, 1],
                A_ub=[[v, 0.99 - j]],
                b_ub=[1.1 + d.SECOND * dc],
                bounds=[(0, 1.25), (0.2, None)],
            )
            self.assertTrue(lp.success)
            self.assertAlmostEqual(f, -lp.fun + 0.99 * 0.3 - x)
            self.assertLess(
                d.order_screen(0.3, 1.25, 0.2, v, j, 1.1, dc + 0.01, 0.45)[2], f
            )

    def test_negative_is_not_clipped(self):
        g, x, f = d.ledger(1, 0.5, 1.6, 1.3, 1, 0.4, 0.7, 0.8)
        self.assertLess(g[0], 0)
        self.assertLess(f[0], 0)
        np.testing.assert_allclose(f + x, g)
        with self.assertRaises(ValueError):
            d.order_screen(0.3, 1.25, 0.2, 1.0, 2.0, 1.1, 0.1, 0.5)
        with self.assertRaises(ValueError):
            d.ledger(1, 0.5, 1.6, 1.3, 1, 0.4, -0.7, 0.8)

    def test_parent_condition(self):
        args = (0.18, 0.14, 0.29, 0.44, 1.0, 1.2, 0.04, 0.1)
        value = d.offer_floor(*args, 0.04, 0.32, 0.99, 0.0)
        self.assertAlmostEqual(value, minimum_spot(*args, 0.04 + 0.32 / 4))
        self.assertGreater(value, minimum_spot(*args, 0.04))
        with self.assertRaises(ValueError):
            d.offer_floor(*args, 0.04, 0.32, -1.0)

    def test_client_rights(self):
        dc = np.array([-0.3, 0.2])
        title, free, dx = d.related_balances(dc)
        np.testing.assert_allclose(2 * title + free, 0.0)
        np.testing.assert_allclose(dx, 0.65625 * dc)
        np.testing.assert_allclose(title, 0.5 * 0.25 * 0.75 * dc / 0.99)

    def test_transfer(self):
        market = [0.7, 0.8, 0.9]
        salt, buyer = d.extra_invoice(market, 0.8, [2.0, 3.0, 4.0])
        np.testing.assert_allclose(salt, [0.2, 0.0, -0.4])
        np.testing.assert_array_equal(salt + buyer, np.zeros(3))
        with self.assertRaises(ValueError):
            d.extra_invoice(0.5, 1.0, -1.0)


if __name__ == "__main__":
    unittest.main()
