"""One-date contract and exit transfer tests on synthetic numerical objects."""

import unittest

import numpy as np

from scripts.lc_evidence.one_date_market import add_exit, verify_trade


class TestDated(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((1, 2, 27))
        self.x[0, :, 12] = 0.2
        self.h = np.array([[[0.0, 0.5], [0.0, -0.5], [0.0, 0.0]]])
        self.q = np.array([[1.0, 1.0]])
        self.pay = np.array([[[1.0, 0.8], [1.0, 1.2]]])
        self.con = np.array([[[1.0, 0.5, 1.0], [0.5, 1.0, 1.0]]])

    def check(self, h=None, q=None, probs=(0.5, 0.5)):
        return verify_trade(
            self.h if h is None else h,
            self.q if q is None else q,
            self.pay,
            self.con,
            [1.0, 1.0, 1.0],
            probs,
            0.5,
        )

    def test_signed_cash_once(self):
        y, flow = add_exit(self.x, self.h[:, :, 1], self.q[:, 1], self.pay[:, :, 1])
        np.testing.assert_allclose(y[:, :, 12:14], [[[0.1, 0.1], [0.3, -0.1]]])
        np.testing.assert_allclose(flow.sum(2), 0.0)
        np.testing.assert_array_equal(self.x[0, :, 12], [0.2, 0.2])
        self.assertFalse(np.shares_memory(y, self.x))

    def test_zero_positions(self):
        y, flow = add_exit(self.x, np.zeros((1, 3)), self.q[:, 1], self.pay[:, :, 1])
        np.testing.assert_array_equal(y, self.x)
        self.assertEqual(abs(flow).max(), 0)
        self.assertGreater(self.check(self.h * 0)["unit"].max(), 0.05)

    def test_analytic_perturbation(self):
        y, _ = add_exit(
            self.x, self.h[:, :, 1], self.q[:, 1], self.pay[:, :, 1] + 1j * 1e-22
        )
        np.testing.assert_allclose(y[0, :, 12].imag / 1e-22, 0.5)

    def test_active_portfolios(self):
        a = self.check()
        for key in ("unit", "cash", "net"):
            self.assertLess(abs(a[key]).max(), 1e-14)
        self.assertGreaterEqual(a["headroom"].min(), 0.0)
        self.assertGreater(self.check(-self.h)["cash"].max(), 0.01)

    def test_combined_limit(self):
        h = self.h.copy()
        h[:, :, 0] = h[:, :, 1]
        self.assertLess(self.check(h)["headroom"].min(), 0.0)

    def test_full_physical_mass(self):
        v = verify_trade(
            self.h,
            self.q,
            np.repeat(self.pay, 2, 1),
            np.repeat(self.con, 2, 1),
            [1, 1, 1],
            np.full(4, 0.25),
            0.5,
        )
        np.testing.assert_allclose(self.check()["marginal"], v["marginal"], atol=1e-14)

    def test_no_double_weight(self):
        with self.assertRaises(ValueError):
            self.check(probs=(0.25, 0.25))
        with self.assertRaises(ValueError):
            add_exit(self.x, self.h[:, :, 1] + 0.1, self.q[:, 1], self.pay[:, :, 1])


class TestIssueDirection(unittest.TestCase):
    def test_implicit_exit(self):
        from scripts.lc_evidence.one_date_market import issue_direction

        def propagate(v):
            x = np.zeros((len(v), 8, 27), dtype=v.dtype)
            x[:, :, 12] = v[:, 0, None]
            return x

        def allocation(x, v):
            return {"forward": 1.2 + 0.3 * x[:, 12] + v[:, 1]}

        def conditions(v, g, H, nxt):
            return np.column_stack((v, g[:, :2] - [0.1, 0.0], H - 1))

        positions = np.array([0.1, 0.0, -0.1])
        price = np.repeat(1.2, 8)
        control = np.zeros((8, 32))
        offset = control.copy()
        offset[:, 1] = np.linspace(-0.01, 0.01, 8)
        slope = np.zeros((8, 32, 27))
        slope[:, 1, 12] = 0.2
        step, jac, rhs = issue_direction(
            np.zeros(32),
            positions,
            1.0,
            price,
            control,
            offset,
            slope,
            propagate,
            allocation,
            conditions,
        )
        self.assertEqual(np.linalg.matrix_rank(jac), 43)
        np.testing.assert_allclose(step[:35], 0, atol=1.0e-13)
        # Passive exit cash changes next-period F through wealth and policy.
        np.testing.assert_allclose(
            step[35:], (0.006 + offset[:, 1]) / 0.95, atol=1.0e-14
        )
        self.assertLess(np.max(abs(jac @ step + rhs)), 1.0e-14)
        with self.assertRaises(ValueError):
            issue_direction(
                np.zeros(32),
                positions,
                1.0,
                price,
                control,
                offset,
                slope,
                propagate,
                allocation,
                lambda *args: np.zeros((44, 36)),
            )
        with self.assertRaises(np.linalg.LinAlgError):
            issue_direction(
                np.zeros(32),
                positions,
                1.0,
                price,
                control,
                offset,
                slope,
                propagate,
                allocation,
                lambda *args: np.zeros((44, 35)),
            )
