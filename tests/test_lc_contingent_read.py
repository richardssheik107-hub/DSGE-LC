"""Portable audit tests for one-event policies. No calibration or private checkpoint."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import contingent_read as cr
from scripts.lc_evidence.record import read


class ReadEvent(unittest.TestCase):
    def test_reuse_controls_not_collateral_states(self):
        def recover(x, y, h):
            return np.column_stack((x[:, 3], y[:, 0], h[:, 0]))

        def adjusted(x):
            return x[:, :1], -x[:, :1], np.zeros((len(x), 1))

        # Keep the third economic coordinate fixed inside each group. Only
        # collateral (index 3) may differ, and it must survive reconstruction.
        m = SimpleNamespace(ns=5, recover=lambda *args: {'out': recover(*args)})
        f = SimpleNamespace(adjusted=adjusted)
        groups = np.array([1, 0, 1, 0])
        state = np.zeros((4, 5))
        state[:, 0] = groups*3.+1.
        state[:, 3] = [.2, .3, -.7, .5]
        out = cr.repeat_controls(m, f, state, groups)
        np.testing.assert_array_equal(out['out'], np.c_[state[:, 3], state[:, 0], -state[:, 0]])
        bad = state.copy()
        bad[2, 4] = .01
        with self.assertRaises(ValueError):
            cr.repeat_controls(m, f, bad, groups)

    def test_limits_apply_to_both_dates_and_settlement(self):
        r, s = cr.PLAN['solve']['limits']
        self.assertEqual((r, s), (1.e-8, 1.e-12))
        exact = dict(current=r, following=r, settlement=s, slack=1.e-8)
        self.assertTrue(cr.accepted(exact))
        for key in ('current', 'following', 'settlement'):
            self.assertFalse(cr.accepted(dict(exact, **{key: np.nextafter(exact[key], np.inf)})), key)
        self.assertFalse(cr.accepted(dict(exact, slack=0.)))

    def test_untrimmed_branch_summary(self):
        def row(i, value, peak):
            a = dict.fromkeys(cr.METRICS, value)
            a.update(sign=i, current=1.e-12, following=peak, slack=.01, settlement=0.,
                     domain=False, binding='debt', gap=(-1.)**i, standby=float(i))
            a['valid'] = cr.accepted(a)
            return a
        result = cr.summarize([row(0, .5, 1.e-9), row(1, 1.5, 2.e-8)])
        self.assertEqual(result['accepted'], 1)
        self.assertEqual(result['failures'], [1])
        self.assertEqual(result['mean'][cr.METRICS.index('spot')], 1.)
        self.assertEqual((result['reserve'], result['rush']), (1, 1))

    def test_frozen_summary_and_physical_account(self):
        v = cr.validate(read(cr.OUT))
        for group in v['results'].values():
            self.assertEqual(set(group['raw']), {'raw.json', 'state.json'})
            for fp in [group['solve'], group['policy'], *group['raw'].values(),
                       group['local_sha256']['outcomes.csv']]:
                self.assertRegex(fp, '^[0-9a-f]{64}$')
            cases = group['cases']
            for name in ('base', 'regular', 'mica', 'both', 'near', 'joint20'):
                a = cases[name]
                self.assertEqual((a['n'], a['accepted'], a['domain']), (16, 16, 0))
                mean = dict(zip(cr.METRICS, a['mean'], strict=True))
                self.assertGreater(mean['inv'], 0.)
                self.assertGreater(mean['physical'], mean['inv'])
                self.assertAlmostEqual(mean['premium']+mean['basis'],
                                       mean['expected_spot']-mean['spot'], 12)
                gap = cr.METRICS.index('gap')
                rush = cr.METRICS.index('rush')
                self.assertAlmostEqual(a['high'][rush], max(0., a['high'][gap]), 13)
                self.assertAlmostEqual(a['low'][rush], max(0., a['low'][gap]), 13)
                self.assertEqual(a['reserve'], 16 if name in ('mica', 'both', 'joint20') else 0)
            self.assertEqual([cases[k]['rush'] for k in ('base', 'near', 'regular')], [16, 8, 0])
            hard = cases['hard25']
            self.assertLess(hard['root'], 1.e-8)
            self.assertGreater(hard['child'], 1.e-8)
            self.assertEqual(hard['failures'], list(range(16)))
            self.assertGreater(hard['lowest'], 0.)
        for k, value in [('child', 2.e-8), ('accepted', 15), ('failures', [17])]:
            invalid = deepcopy(v)
            invalid['results']['reference']['cases']['base'][k] = value
            with self.assertRaises(ValueError):
                cr.validate(invalid)


if __name__ == '__main__':
    unittest.main()
