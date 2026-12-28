"""#714. Synthetic pre-window quantities, using the real BOTH context."""
import unittest
from unittest.mock import patch

from scripts.lc_evidence import dispatch_exposure_rule as rule, dispatch_model
from tests.test_lc_dispatch_defer_problem import factory


class ExposureRuleTests(unittest.TestCase):
    def setUp(self):
        t = self.t = factory()
        t.ix = 1
        t.kind = 'near'
        t.volume = 1.25*t.m.c0.q
        self.ratios = {('near', 'median'): 1.25, ('near', 'max'): 1.75, ('strip', 'max'): 8.}
        self.source = self.enterContext(patch.object(rule.live_limits, 'sizes', return_value=self.ratios))

    def test_changes_only_dynamic_allowance_and_restores_it(self):
        t = self.t
        with dispatch_model.installed(t, 'both'):
            before = vars(t).copy()
            with rule.installed(t) as sizes:
                self.source.assert_called_once_with()
                self.assertEqual(sizes, {'old': before['volume'], 'new': 1.75*t.m.c0.q})
                self.assertTrue(all(type(value) is float for value in sizes.values()))
                self.assertEqual(t.volume, sizes['new'])
                self.assertEqual(vars(t).keys(), before.keys())
                for k, value in before.items():
                    if k != 'volume':
                        self.assertIs(vars(t)[k], value)
            self.assertIs(t.volume, before['volume'])

    def test_exception_and_rejected_nested_call(self):
        t = self.t
        with dispatch_model.installed(t, 'both'):
            old = t.volume
            with self.assertRaisesRegex(RuntimeError, 'interrupt'):
                with rule.installed(t) as sizes:
                    with self.assertRaises(ValueError), rule.installed(t):
                        self.fail('Nested widening')
                    self.assertEqual(t.volume, sizes['new'])
                    raise RuntimeError('interrupt')
            self.assertIs(t.volume, old)

    def test_rejects_wrong_arm_stale_limit_or_incomplete_widening(self):
        t = self.t
        with self.assertRaises(ValueError), rule.installed(t):
            self.fail('Missing BOTH')
        with dispatch_model.installed(t, 'identity'), self.assertRaises(ValueError), rule.installed(t):
            self.fail('Wrong arm')
        with dispatch_model.installed(t, 'both'):
            original = t.volume
            t.volume += .001
            with self.assertRaises(ValueError), rule.installed(t):
                self.fail('Stale limit')
            self.assertEqual(t.volume, original+.001)
            t.volume = original
            self.ratios['near', 'max'] = self.ratios['near', 'median']
            with self.assertRaises(ValueError), rule.installed(t):
                self.fail('Unchanged limit')
            self.assertIs(t.volume, original)


if __name__ == '__main__':
    unittest.main()
