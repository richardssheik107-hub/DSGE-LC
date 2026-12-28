"""Public-source and exact synthetic checks for the #686 line-load test."""
from fractions import Fraction
from unittest import TestCase

from scripts.lc_evidence import dispatch_flex_usage as flex


class FlexUsageTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = flex.compute()

    def test_public_calendar_and_original_disclosed_capacity(self):
        self.assertEqual(self.result['dedicated_proration'], [181, 365])
        self.assertFalse(self.result['hard_100_percent_limit_verified'])
        for key, days, rate in (('LC', [153, 66], 12750), ('OH', [167, 76], 15000)):
            rec = self.result['products'][key]
            self.assertEqual(rec['flexible_days'], days)
            self.assertEqual(rec['flexible_annual_t'], rate)
            original, prorated = (rec[k] for k in ('disclosed', 'prorated'))
            self.assertEqual(original['flexible_t'], prorated['flexible_t'])
            self.assertEqual(original['dedicated_t'], [15000., 7500.])
            self.assertAlmostEqual(prorated['dedicated_t'][1], 15000. * 181. / 365.)
            for cap, f, d in zip(rec['printed_capacity_t'], original['flexible_t'],
                                 original['dedicated_t'], strict=True):
                self.assertLessEqual(abs(f + d - cap), .005)

    def test_rejection_and_witness_under_both_load_assumptions(self):
        for key, rec in self.result['products'].items():
            for timing in ('disclosed', 'prorated'):
                row = rec[timing]
                with self.subTest(product=key, timing=timing):
                    self.assertGreater(row['fixed_shortfall_t'], 1000.)
                    bounded, uncapped = (row['scenarios'][k] for k in ('bounded', 'uncapped'))
                    self.assertGreater(bounded['minimum_change_pp'], uncapped['minimum_change_pp'])
                    self.assertAlmostEqual(bounded['witness'][1][0], 1.)
                    self.assertGreater(uncapped['witness'][1][0], 1.)
                    for result in (bounded, uncapped):
                        self.assertFalse(result['fixed_feasible'])
                        a, b = result['witness']
                        for i, rates in enumerate((a, b)):
                            self.assertGreaterEqual(min(rates), 0.)
                            output = rates[0] * row['dedicated_t'][i] + rates[1] * row['flexible_t'][i]
                            self.assertAlmostEqual(output, rec['output_t'][i] + (.005 if i == 0 else -.005))
                        self.assertAlmostEqual(100 * max(abs(x - y) for x, y in zip(a, b)),
                                               result['minimum_change_pp'])

    def test_numerical_and_exact_checks_agree_when_the_upper_bound_is_slack(self):
        d, f = (tuple(map(Fraction, values)) for values in ((100, 50), (50, 20)))
        rec = flex._compare(d, f, (Fraction(60), Fraction(34)))
        bounded, uncapped = (rec['scenarios'][k] for k in ('bounded', 'uncapped'))
        expected = (Fraction('33.995') - Fraction('60.005') / 2) / 70 * 100
        self.assertAlmostEqual(bounded['minimum_change_pp'], float(expected))
        self.assertEqual(bounded['minimum_change_pp'], uncapped['minimum_change_pp'])
