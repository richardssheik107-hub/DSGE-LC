"""Synthetic, equal-probability tests. No historical data are required."""

import unittest

import numpy as np

from scripts.lc_evidence.conditional_clearing import audit_exchange


class TestExchange(unittest.TestCase):
    def sample(self, **overrides):
        args = {
            "current": np.ones(4),
            "future": np.ones((2, 4)),
            "beta": 0.99,
            "gamma": np.ones(4),
            "old_price": 0.99,
            "old_debt": [0, 0, -0.25, 0.25],
            "old_near": 1.0,
            "old_positions": [-0.1, 0.1, 0],
            "exits": [[0.9, 1.2], [1.1, 0.8]],
            "price": 0.99,
            "debt": [0, 0, -0.25, 0.25],
            "quotes": [1.0, 1.0],
            "positions": [[-0.1, 0], [0.1, 0], [0.0, 0]],
            "limit": 0.1,
            "floors": [-1, -1, -0.25],
            "collateral_per_unit": 0.5,
        }
        return audit_exchange(**{**args, **overrides})

    def test_identity(self):
        result = self.sample()
        self.assertTrue(np.array_equal(result["future"], np.ones((2, 4))))
        for k in ("bond", "support", "ledger"):
            self.assertLess(result[k], 1e-14)

    def test_financing_feedback(self):
        result = self.sample(positions=[[-0.05, 0.04], [0.1, 0], [-0.05, -0.04]])
        self.assertLess(result["ledger"], 1e-14)
        self.assertGreater(result["bond"], 1e-6)
        self.assertLess(result["future"][0, 3], 1)

    def test_bad_limit(self):
        self.assertLess(
            self.sample(positions=[[-0.1, 0.04], [0.1, 0], [0, -0.04]])["gross_slack"],
            0,
        )

    def test_bad_inputs(self):
        for changes in (
            {"future": [[1] * 4]},
            {"old_debt": [1] * 4},
            {"price": 0},
            {"quotes": [np.nan, 1]},
            {"current": [0, 1, 1, 1]},
        ):
            with self.assertRaises(ValueError):
                self.sample(**changes)

    def test_second_quote_is_not_free(self):
        result = self.sample(quotes=[1.0, 1.01])
        self.assertGreater(result["support"], 0.009)
        self.assertEqual(result["ledger"], 0.0)


if __name__ == "__main__":
    unittest.main()
