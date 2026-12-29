"""Portable tests of the registered #735 rank and opening-span diagnostics."""

import copy
import json
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_local_rank as rank


def observations():
    direction = np.arange(22, dtype=float)
    return direction[:, None] * np.array([.25, .5, .75, 1., 1.25])


class LocalRankTests(unittest.TestCase):
    def test_known_spectrum_and_standardization(self):
        J = np.zeros((22, 5, 8))
        values = np.arange(1., 9.)
        for i, value in enumerate(values):
            J[i, i % 4, i] = value
        expected = values / np.sqrt(22.)
        observed = observations()
        report = rank.summary(J, observed, rank.DATES)
        raw = report['blocks']['primary']['raw']
        scaled = report['blocks']['primary']['standardized']
        np.testing.assert_allclose(raw['singular_values'], expected[::-1])
        np.testing.assert_allclose(raw['column_norms'], expected)
        np.testing.assert_allclose(raw['cosine'], np.eye(8), atol=1e-15)
        np.testing.assert_allclose(raw['weakest_direction'], np.eye(8)[0], atol=1e-15)
        uncertainty = observed.std(axis=0, ddof=1)[np.arange(8) % 4]
        np.testing.assert_allclose(scaled['column_norms'], expected / uncertainty)
        self.assertAlmostEqual(raw['kappa'], 8.)
        self.assertEqual(raw['numerical_rank'], 8)
        self.assertEqual(report['blocks']['without_q1']['months'], 16)
        self.assertEqual(report['blocks']['without_basis']['months'], 22)
        self.assertEqual(report['blocks']['without_feb_mar']['months'], 20)
        self.assertIsNone(report['opening_stress'])
        self.assertTrue(rank.check(json.loads(json.dumps(report, allow_nan=False))))

    def test_auxiliary_plan_and_column_collinearity(self):
        J = np.zeros((22, 5, 8))
        J[0, 0, 0], J[0, 0, 1] = 1., -2.
        J[1, 1, 2] = 1.
        J[2, 2, 3] = 1.
        J[3, 3, 4] = 1.
        J[4, 4, 5] = 1.
        J[5, 0, 6] = 1.
        report = rank.summary(J, observations(), rank.DATES)
        primary = report['blocks']['primary']['standardized']
        self.assertEqual(primary['numerical_rank'], 5)
        self.assertEqual(primary['weak_count'], 3)
        self.assertAlmostEqual(primary['cosine'][0][1], -1.)
        self.assertIn(['adjustment_q', 'k'], primary['high_cosine_pairs'])
        self.assertEqual(primary['column_norms'][5], 0.)
        self.assertTrue(all(v is None for v in primary['cosine'][7]))
        self.assertIsNone(primary['kappa'])
        plan = report['blocks']['with_plan']['standardized']
        self.assertEqual(plan['numerical_rank'], 6)
        self.assertGreater(plan['column_norms'][5], 0.)

    def test_conditional_groups_remove_other_directions(self):
        J = np.zeros((22, 5, 8))
        for i in range(8):
            J[i, 0, i] = 1.
        J[:, :, 3] = J[:, :, 0]
        report = rank.summary(J, observations(), rank.DATES)
        production = report['groups']['production']
        inventory = report['groups']['inventory']
        other = report['groups']['demand_ore_finance']
        self.assertEqual(production['parameters'], ['adjustment_q', 'k', 'chi'])
        self.assertAlmostEqual(production['others_fixed']['kappa'], 1.)
        self.assertEqual(production['conditional_on_others']['numerical_rank'], 2)
        self.assertEqual(production['conditional_on_others']['s_min'], 0.)
        self.assertIsNone(inventory['conditional_on_others']['kappa'])
        self.assertAlmostEqual(other['conditional_on_others']['kappa'], 1.)

    def test_leave_one_extrema_recompute_variance_and_norm(self):
        rng = np.random.default_rng(735)
        J = rng.normal(size=(22, 5, 8))
        obs = rng.normal(size=(22, 5)) + np.array([1., 2., 3., 4., 5.])
        report = rank.summary(J, obs, rank.DATES)
        smallest, kappas = [], []
        for omit in range(22):
            ret = np.arange(22) != omit
            sd = obs[ret, :4].std(axis=0, ddof=1)
            matrix = (J[ret, :4, :] / sd[None, :, None] / np.sqrt(21.)).reshape(-1, 8)
            s = np.linalg.svd(matrix, compute_uv=False)
            smallest.append(s[-1])
            kappas.append(s[0] / s[-1])
        leaves = report['leave_one']
        self.assertTrue(all(leaves[name]['defined'] == 22 for name in ('s_min', 'kappa')))
        for name, expected in (('s_min', smallest), ('kappa', kappas)):
            for key, i in (('minimum', np.argmin(expected)), ('maximum', np.argmax(expected))):
                self.assertEqual(leaves[name][key]['omitted'], rank.DATES[i])
                self.assertAlmostEqual(leaves[name][key]['value'], expected[i])

    def test_opening_movement_shared_only_at_february_and_march(self):
        J = np.zeros((22, 5, 8))
        Z = np.zeros((22, 5, 2))
        Z[:, 0, 0], Z[:, 1, 1] = 1., 1.
        feb, mar = (rank.DATES.index(day) for day in rank.SHARED)
        J[[feb, mar], 0, 0] = [1., -1.]
        J[[feb, mar], 1, 1] = [1., 1.]
        J[np.array([0, 1, 2, 3]), 2, [2, 3, 4, 5]] = 1.
        report = rank.summary(J, observations(), rank.DATES, Z)
        stress = report['opening_stress']
        free, shared = stress['free_monthly'], stress['shared_feb_mar']
        self.assertEqual(free['nuisance_rank'], 44)
        self.assertEqual(shared['nuisance_rank'], 42)
        np.testing.assert_array_equal(free['column_norms'][:2], [0., 0.])
        self.assertGreater(shared['column_norms'][0], 0.)
        self.assertEqual(shared['column_norms'][1], 0.)
        self.assertEqual(shared['numerical_rank'], free['numerical_rank'] + 1)
        np.testing.assert_array_equal(report['blocks']['without_feb_mar']['raw']['column_norms'][:2],
                                      [0., 0.])
        no_nuisance = rank.summary(J, observations(), rank.DATES, np.zeros_like(Z))
        self.assertEqual(no_nuisance['opening_stress']['free_monthly']['nuisance_rank'], 0)
        self.assertEqual(no_nuisance['opening_stress']['free_monthly']['singular_values'],
                         report['blocks']['primary']['standardized']['singular_values'])

    def test_zero_variance_and_zero_sensitivity_are_distinct(self):
        J = np.zeros((22, 5, 8))
        obs = observations()
        obs[:, 3] = .1
        report = rank.summary(J, obs, rank.DATES, np.zeros((22, 5, 2)))
        primary = report['blocks']['primary']
        self.assertIsNone(primary['standardized'])
        self.assertEqual(primary['zero_sd_columns'], [rank.OBSERVABLES[3]])
        self.assertTrue(all(x == 0. for x in primary['raw']['singular_values']))
        self.assertIsNone(primary['raw']['weakest_direction'])
        self.assertIsNone(primary['raw']['singular_ratios'])
        self.assertEqual(primary['raw']['weak_count'], 8)
        self.assertEqual(report['blocks']['without_basis']['standardized']['numerical_rank'], 0)
        self.assertIsNone(report['groups'])
        self.assertEqual(report['leave_one']['numerical_rank']['defined'], 0)
        self.assertEqual(report['opening_stress'], dict(free_monthly=None, shared_feb_mar=None))

    def test_input_and_public_schema_validation(self):
        J = np.zeros((22, 5, 8))
        observed = observations()
        with self.assertRaises(ValueError):
            rank.summary(J, observed, rank.DATES[::-1])
        with self.assertRaises(ValueError):
            rank.summary(J[:, :4], observed, rank.DATES)
        with self.assertRaises(ValueError):
            rank.summary(J, observed, rank.DATES, np.zeros((22, 4, 2)))
        changed = J.copy()
        changed[3, 1, 2] = np.nan
        with self.assertRaises(ValueError):
            rank.summary(changed, observed, rank.DATES)
        report = rank.summary(J, observed, rank.DATES)
        changed = copy.deepcopy(report)
        changed['blocks']['primary']['observed_levels'] = observed.tolist()
        with self.assertRaises(ValueError):
            rank.check(changed)
        changed = copy.deepcopy(report)
        changed['blocks']['primary']['raw']['numerical_rank'] = 8
        with self.assertRaises(ValueError):
            rank.check(changed)


if __name__ == '__main__':
    unittest.main()
