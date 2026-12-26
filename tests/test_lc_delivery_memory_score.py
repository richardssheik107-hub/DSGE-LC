"""Synthetic #559 checks of the root, two moments and comparable market scores."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_memory_score as m
from tests.test_lc_delivery_history_market import Tree, inputs, panel
from tests.test_lc_delivery_informed_score import root


class LogTree(Tree):
    def __init__(self):
        super().__init__()
        self.m = SimpleNamespace(
            c0=SimpleNamespace(q=2.),
            p=SimpleNamespace(inventory_survival=.9, shock_persistence=[.5, .3, .0, .8]),
            prob=np.full(16, 1/16), primitive=[.1, .2], now=.7, later=.3, end=0.)
        self.m.positive_anchor = np.ones(24)
        self.m.positive_anchor[[0, 16]] = 2.

    def allocation(self, x, v):
        q, spot, forward, planned, physical = (self.m.positive_anchor[k]*np.exp(v[:, k])
                                              for k in (0, 4, 5, 16, 17))
        return dict(spot=spot, q=q, physical=physical, forward=forward, planned=planned,
                    inv=physical/2, client=physical/4, earmarked=physical/4,
                    physical_delivery=.9*x[:, 1]+q-physical)

    def move(self, x, z):
        out = super().move(x, z)
        out[:, :, 4] = z['q'][:, None]
        out[:, :, 17] = z['planned'][:, None]
        return out


def tree(t, cover, n, prior_growth, shift=None):
    x = [root(t, cover, 2*n+1, 1.)[None, :]]
    x[0][0, 17] = t.m.c0.q*np.exp(prior_growth)
    if shift is None:
        dp, dq, dh, growth, basis = .05, .02, -.02, .0, .01
    else:
        dp, dq, dh, growth, basis = -.04, -.03, .02, .03, .03
        x[0][0, [0, 23]] += shift[0]
        x[0][0, 1] += shift[1]
    v = []
    for j in range(5):
        z = np.zeros((8**j, 32))
        z[:, 0], z[:, 4], z[:, 5] = dq*j, dp*j, dp*j+basis
        z[:, 16], z[:, 17] = dq*j+growth, dh*j
        v.append(z)
        if j < 4:
            x.append(t.move(x[j], t.allocation(x[j], z)).reshape(-1, t.ns))
    return x, v


class MemoryScoreTest(unittest.TestCase):
    def setUp(self):
        self.t = LogTree()
        self.info = inputs()
        for month, item in self.info.items():
            item['first'] = m.market.month_offset(month, 1)
        self.panel = panel()
        self.first = m.seq.DAYS[0]
        self.delayed = m.seq.news.DELAYED
        self.visits = []
        self.missing = set()
        self.inconsistent_shift = False
        series = {}
        for d in m.seq.DAYS:
            mo, depth = m.market.opening(d)
            j = depth-1
            stats = m.market.measure(np.tile([.05, .02, -.02, .01], (8**depth, 1)), mo, j)
            stats['remaining'] = 4-j
            series[d] = stats
        self.original = dict(series=series, coverage=dict(n=len(series), missing={}))
        for p in (patch.object(m, 'fingerprints', return_value={}),
                  patch.object(m.update, 'signed', return_value=(self.original, ['mock_a', 'mock_b'])),
                  patch.object(m.seq.cv.a, 'root', side_effect=root)):
            p.start()
            self.addCleanup(p.stop)

    def loader(self, d, n):
        self.visits.append((d, n))
        if (d, n) in self.missing:
            return None
        mo, _ = m.market.opening(d)
        item = self.info[mo]
        prior_growth = self.panel.get(item['first'], {'g': .03})['g']
        shift = [-.01 if d == self.delayed else .02, -.01]
        if self.inconsistent_shift and d == self.first and n == 7:
            shift[1] += .004
        return (*tree(self.t, item['amount'], n, prior_growth),
                *tree(self.t, item['amount'], n, prior_growth, shift=shift))

    def score(self):
        return m.score(self.t, self.loader, self.info, self.panel, 'X:/mock')

    def test_improved_fitted_moments_do_not_imply_a_market_win(self):
        r = self.score()
        self.assertEqual(len(self.visits), 22*8)
        self.assertEqual(len(set(self.visits)), 22*8)
        first = self.first
        signs = {'544': [.05, .02, -.02, .01], '558': [-.04, -.03, .02, .03],
                 'same_information': [.03, .03, 0., 0.], 'later_quote': [.04, .03, 0., 0.]}
        for arm, y in signs.items():
            z = r['arms'][arm]['series'][first]
            np.testing.assert_allclose(z['mean'], y, atol=1.e-12)
            self.assertEqual((z['child_layer'], z['branches']), (1, 64))
        z = r['arms']['558']['series'][self.delayed]
        self.assertEqual((z['child_layer'], z['branches'], z['remaining']), (2, 512, 2))
        self.assertEqual(z['by_scope']['steel']['matches']['output'], 512)
        self.assertEqual(z['by_scope']['primary']['matches']['output'], 0)
        self.assertLess(r['contrasts']['544_to_558']['scopes']['primary']['joint_gain'], 0.)
        fit = r['conditioning_fit']
        self.assertEqual(fit['whole_window']['plan_growth']['improved'], 22)
        self.assertEqual(fit['whole_window']['prior_basis']['improved'], 22)
        self.assertAlmostEqual(fit['whole_window']['plan_growth']['mae_544'], .03)
        self.assertAlmostEqual(fit['whole_window']['prior_basis']['mae_544'], .02)
        self.assertAlmostEqual(fit['whole_window']['plan_growth']['mae_558'], 0.)
        self.assertAlmostEqual(fit['monthly'][first]['models']['558']['output_identity']['execution'], -.06)
        self.assertAlmostEqual(fit['monthly'][self.delayed]['control'][0], -.01)
        self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)

    def test_cannot_change_inventory_opening_or_pair_specific_history(self):
        self.inconsistent_shift = True
        with self.assertRaises(AssertionError):
            self.score()
        x = np.zeros(27)
        X = x.copy()
        X[18] = .01
        with self.assertRaises(AssertionError):
            m.root_shift(x, X, np.ones(2))
        X = x.copy()
        X[[0, 23]] = .1
        with self.assertRaisesRegex(ValueError, 'bounded history'):
            m.root_shift(x, X, np.ones(2)*.01)

    def test_both_targets_of_a_shared_opening_are_independent(self):
        mo, _ = m.market.opening(self.delayed)
        sibling, = [d for d in self.info[mo]['dates'] if d != self.delayed]
        self.missing.add((self.delayed, 1))
        r = self.score()
        self.assertEqual(r['coverage']['missing'][self.delayed]['missing_pairs'], [1])
        self.assertIn(sibling, r['coverage']['dates'])
        self.assertNotIn(self.delayed, r['coverage']['dates'])
        self.assertTrue(all(a['monthly']['n'] == 21 for a in r['arms'].values()))
        self.assertEqual(r['conditioning_fit']['n'], 21)

    def test_signed_base_and_output_log_identities_are_independent(self):
        self.original['series'][self.first]['mean'][1] += .01
        with self.assertRaises(AssertionError):
            self.score()
        x, v, _, _ = self.loader(self.first, 0)
        d = m.tangent.NUM
        with patch.object(m.tangent, 'NUM', (d[0]-1, d[1])):
            v[0][0, d[0]-1] += .2
            with self.assertRaises(AssertionError):
                m.date_values(self.t, x, v, 1)

    def test_public_projection_and_small_common_cohort(self):
        r = self.score()
        fake = deepcopy(r)
        fake['baseline'].append('MOCK_PRIVATE_WITNESS')
        fake['market'][self.first]['prev'] = 987654321.2
        o = m.summary(fake)
        self.assertEqual(o, m.summary(r))
        self.assertEqual(o['common_months'], 22)
        self.assertEqual(o['conditioning_fit']['plan_growth']['improved'], 22)
        self.assertEqual(o['contrasts']['544_to_558']['primary']['joint'], 'negative')
        self.assertEqual(o['arms']['558']['scopes']['steel']['days_all_branches']['output'], 22)
        m.update.report.validate_counts(o)
        for text in (*m.seq.DAYS, 'MOCK_PRIVATE_WITNESS', '987654321.2'):
            self.assertNotIn(text, json.dumps(o, allow_nan=False))
        self.missing = {(d, i) for d in m.seq.DAYS[5:] for i in m.informed.PAIRS}
        small = m.summary(self.score())
        self.assertIsNone(small['common_months'])
        self.assertIsNone(small['conditioning_fit'])
        self.assertIsNone(small['contrasts'])
