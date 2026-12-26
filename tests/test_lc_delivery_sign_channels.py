"""Synthetic tests for population covariance in complete compressed sign trees."""

from itertools import product
from math import prod
import unittest

import numpy as np

from scripts.lc_evidence import delivery_sign_channels as channels


def signs(layers):
    return np.array(list(product((-1, 1), repeat=3 * layers)))


def enumerate_coefficients(y, layers):
    """Sum positive and negative sign assignments independently of the tensor transform."""
    assignments = list(product((-1, 1), repeat=3 * layers))
    coefficients = []
    for masks in product(range(8), repeat=layers):
        selected = [3 * period + sign for period, mask in enumerate(masks)
                    for sign in range(3) if mask & (1 << sign)]
        positive = [prod(point[i] for i in selected) == 1 for point in assignments]
        keep = np.array(positive)
        coefficients.append((y[keep].sum(axis=0) - y[~keep].sum(axis=0)) / len(y))
    return np.array(coefficients)


class DeliverySignChannels(unittest.TestCase):
    def test_pure_same_period_products_and_cross_period_products_are_not_single_signs(self):
        s = signs(2)
        vectors = [np.array(pair) for pair in [(3, -2), (4, 6), (5, -4), (2, -1)]]
        y = np.array([9, -7]) + np.stack([s[:, 0] * s[:, 1], s[:, 3] * s[:, 4] * s[:, 5],
                                        s[:, 1] * s[:, 4], s[:, 2]], axis=1) @ np.array(vectors)
        result = channels.decompose(y)
        first, last, cross, single = [np.outer(v, v) for v in vectors]
        np.testing.assert_allclose(result["mean"], [9, -7], atol=1e-13)
        np.testing.assert_allclose(result["parts"]["first"], first + single, atol=1e-13)
        np.testing.assert_allclose(result["parts"]["last"], last, atol=1e-13)
        np.testing.assert_allclose(result["parts"]["interaction"], cross, atol=1e-13)
        np.testing.assert_array_equal(result["parts"]["middle"], np.zeros((2, 2)))
        np.testing.assert_allclose(result["single_sign"][1, 3], single, atol=1e-13)
        for key, value in result["single_sign"].items():
            if key != (1, 3):
                np.testing.assert_allclose(value, 0, atol=1e-13)
        np.testing.assert_allclose(result["by_periods"][1, 2], cross, atol=1e-13)
        np.testing.assert_allclose(result["covariance"], np.cov(y.T, bias=True), atol=1e-13)

    def test_full_three_layer_coefficients_match_independent_enumeration(self):
        rng = np.random.default_rng(123)
        y = rng.integers(-8, 11, size=(512, 3))
        expected = enumerate_coefficients(y, layers=3)
        result = channels.decompose(y)
        np.testing.assert_array_equal(result["masks"], list(product(range(8), repeat=3)))
        np.testing.assert_allclose(result["coefficients"], expected, atol=1e-13)
        assessed = {}
        for masks, weights in zip(result["masks"], expected, strict=True):
            key = tuple(i + 1 for i, mask in enumerate(masks) if mask != 0)
            if key:
                assessed.setdefault(key, np.zeros((3, 3)))
                assessed[key] += np.outer(weights, weights)
        for key, matrix in assessed.items():
            np.testing.assert_allclose(result["by_periods"][key], matrix, atol=1e-13)
        np.testing.assert_allclose(result["parts"]["middle"], assessed[2,], atol=1e-13)
        np.testing.assert_allclose(result["parts"]["interaction"],
                                   sum(matrix for k, matrix in assessed.items() if len(k) >= 2),
                                   atol=1e-13)

        # Condition on the first and last layers using independent enumeration.
        pairs = {}
        for assignment, point in zip(signs(3), y, strict=True):
            pairs.setdefault(tuple(assignment[:3]) + tuple(assignment[-3:]), []).append(point)
        means = np.array([np.mean(values, axis=0) for values in pairs.values()])
        within = np.mean([np.cov(np.asarray(values).T, bias=True) for values in pairs.values()], axis=0)
        between = np.cov(means.T, bias=True)
        np.testing.assert_allclose(between, assessed[1,] + assessed[3,] + assessed[1, 3], atol=1e-13)
        np.testing.assert_allclose(between + within, result["covariance"], atol=1e-13)

    def test_first_last_interaction_is_visible_when_every_single_period_mean_is_constant(self):
        s = signs(3)
        interaction = s[:, 0] * s[:, 6] * s[:, 8]
        y = (13 + interaction)[:, None]
        result = channels.decompose(y)
        np.testing.assert_array_equal(result["mean"], [13.0])
        np.testing.assert_array_equal(result["by_periods"][1, 3], [[1.0]])
        for name in ("first", "middle", "last"):
            np.testing.assert_array_equal(result["parts"][name], [[0.0]])
        np.testing.assert_array_equal(result["parts"]["interaction"], result["covariance"])

    def test_small_change_coefficients_survive_large_shared_levels(self):
        s = signs(2)
        # Binary powers make the perturbations exactly representable at these offsets.
        values = np.column_stack((s[:, 0] * s[:, 4] * 2.0**-8, s[:, 1] * s[:, 2] * 2.0**-26))
        base = np.array([2.0**38, 2.0**20])
        original = channels.decompose(values + base)
        tiny = channels.decompose(values * 2.0**-20)
        unshifted = channels.decompose(values)
        np.testing.assert_array_equal(original["mean"], base)
        np.testing.assert_array_equal(original["coefficients"][1:], unshifted["coefficients"][1:])
        np.testing.assert_array_equal(tiny["covariance"], unshifted["covariance"] * 2.0**-40)

    def test_mean_preserves_small_remainder_after_opposite_large_levels(self):
        y = np.ones((64, 1))
        y[:2, 0] = [1e16, -1e16]
        result = channels.decompose(y)
        np.testing.assert_array_equal(result["mean"], [62 / 64])
        np.testing.assert_array_equal(result["coefficients"][0], result["mean"])
        constant = channels.decompose(np.full((512, 1), 1e308))
        np.testing.assert_array_equal(constant["mean"], [1e308])
        np.testing.assert_array_equal(constant["covariance"], [[0]])

    def test_dead_branches_or_nonfinite_results_cannot_be_decomposed(self):
        for y in (np.zeros((63, 2)), np.zeros((512, 0)), np.zeros((64,)), np.zeros((8, 8, 1))):
            with self.assertRaisesRegex(ValueError, "complete ordered rows"):
                channels.decompose(y)
        for y in (np.full((64, 1), np.nan), np.full((512, 1), np.inf), np.zeros((64, 1), complex)):
            with self.assertRaisesRegex(ValueError, "finite real"):
                channels.decompose(y)


if __name__ == "__main__":
    unittest.main()
