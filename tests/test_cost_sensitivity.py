"""Numerical invariants of the finite-horizon cost-persistence experiment."""
from dataclasses import asdict
import unittest

import numpy as np

from model.dsge import Parameters
from scripts.run_cost_persistence_sensitivity import run_experiment, validate_settings


class CostSensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.defaults_before = asdict(Parameters())
        cls.report, cls.rows = run_experiment([0.75], 0.001, 3)

    def test_invalid_ar_and_amplitude_are_rejected(self):
        for rho in (-1.0, 1.0, float('nan'), float('inf')):
            with self.subTest(rho=rho), self.assertRaises(ValueError):
                validate_settings([rho], 0.001, 3)
        for scale in (0.0, -0.01, float('nan'), float('inf')):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                validate_settings([0.75], scale, 3)

    def test_uniform_risk_halving_preserves_slopes_and_leading_portfolio(self):
        large, small = self.report['cases']
        check = self.report['amplitude_checks'][0]
        self.assertLess(check['linear_response_doubling_max_abs_error'], 1e-8)
        np.testing.assert_allclose(large['leading_portfolio'], small['leading_portfolio'],
                                   rtol=1e-7, atol=1e-9)
        self.assertAlmostEqual(sum(large['leading_portfolio']), 0.0, places=12)
        self.assertTrue(self.report['all_linear_solution_checks_passed'])
        self.assertTrue(self.report['all_sampled_local_domain_checks_passed'])
        self.assertTrue(check['quadratic_residual_scaling_observed'])
        for row in self.rows:
            self.assertAlmostEqual(row['z_m_log_deviation'],
                                   row['sigma'] * 0.75 ** row['month'], places=12)

    def test_linear_evidence_never_promotes_the_nonlinear_or_empirical_claim(self):
        self.assertEqual(asdict(Parameters()), self.defaults_before)
        self.assertFalse(self.report['industry_structural_parameters_estimated'])
        self.assertFalse(self.report['complete_nonlinear_equilibrium_solved'])
        self.assertFalse(self.report['stationary_wealth_distribution_validated'])
        self.assertGreater(self.report['strict_original_nonlinear_failed_points'], 0)
        for case in self.report['cases']:
            self.assertEqual(case['wealth_unit_root_count'], 3)
            self.assertFalse(case['strict_original_nonlinear_conditions_passed'])
            self.assertGreater(case['original_nonlinear_audit']['max_original_residual'], 1e-8)


if __name__ == '__main__':
    unittest.main()
