"""Synthetic #552 tests for announcement timing, Q accounting, and safe scoring."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_update_score as m
from tests.test_lc_delivery_history_market import Tree, inputs, panel
from tests.test_lc_delivery_informed_score import root


class PlanTree(Tree):
    def allocation(self, x, v):
        state = super().allocation(x, v)
        state['planned'] = state['q']*np.exp(-.02)
        return state

    def move(self, x, z):
        out = super().move(x, z)
        out[:, :, 4] = z['q'][:, None]
        out[:, :, 17] = z['planned'][:, None]
        return out


def original(t, cover, n, prior_growth):
    x = [root(t, cover, 2*n+1, 1.)[None, :]]
    x[0][0, 17] = t.m.c0.q*np.exp(prior_growth)
    v = []
    for j in range(5):
        count = len(x[j])
        spot = np.full(count, np.exp(.05*j))
        q = np.full(count, 2.*np.exp(.02*j))
        h = np.full(count, np.exp(-.02*j))
        f = spot*np.exp(.03*j)
        v.append(np.column_stack((spot, q, h, f, np.zeros((count, 28)))))
        if j < 4:
            x.append(t.move(x[j], t.allocation(x[j], v[j])).reshape(-1, t.ns))
    return x, v


def resolved(t, x, v, j, g):
    w = [z.copy() for z in v[j:]]
    w[0][:, 0] *= np.exp(-.06)
    w[0][:, 1] *= np.exp(.02)
    w[0][:, 2] *= np.exp(.03)
    w[0][:, 3] = w[0][:, 0]*np.exp(.04)
    y = [x[j].copy()]
    y[0][:, 17] = np.exp(g)*y[0][:, 4]
    for u in w[:-1]:
        y.append(t.move(y[-1], t.allocation(y[-1], u)).reshape(-1, t.ns))
    return y, w


class UpdateScoreTest(unittest.TestCase):
    def setUp(self):
        self.t = PlanTree()
        self.t.m.prob = np.full(16, 1/16)
        self.info = inputs()
        for month, item in self.info.items():
            item['first'] = m.market.month_offset(month, 1)
        self.panel = panel()
        self.visits = []
        self.missing = set()
        self.first = m.seq.DAYS[0]
        self.delayed = m.seq.news.DELAYED
        series = {}
        for d in m.seq.DAYS:
            mo, depth = m.market.opening(d)
            j = depth-1
            n = 8**depth
            z = m.market.measure(np.tile([.05, .02, -.02, .03*j], (n, 1)), mo, j)
            z['remaining'] = 4-j
            series[d] = z
        self.old = dict(series=series, coverage=dict(n=len(series), missing={}))
        for p in (patch.object(m, 'fingerprints', return_value={}),
                  patch.object(m, 'signed', return_value=(self.old, ['mock_a', 'mock_b'])),
                  patch.object(m.seq.cv.a, 'root', side_effect=root)):
            p.start()
            self.addCleanup(p.stop)

    def loader(self, d, n):
        self.visits.append((d, n))
        if (d, n) in self.missing:
            return None
        mo, layer = m.market.opening(d)
        item = self.info[mo]
        prior_growth = self.panel.get(item['first'], {'g': .03})['g']
        x, v = original(self.t, item['amount'], n, prior_growth)
        g = self.panel[d]['g']
        X, V = resolved(self.t, x, v, layer-1, g)
        return x, v, X, V

    def score(self):
        return m.score(self.t, self.loader, self.info, self.panel, 'X:/mock')

    def test_announcement_and_execution_are_separate_on_every_branch(self):
        o = self.score()
        self.assertEqual(len(self.visits), 22*8)
        self.assertEqual(len(set(self.visits)), len(self.visits))
        d = self.first
        for arm, values in (('544', [.05, .02, -.02, .03]),
                            ('plan_only', [.05, .07, -.02, .03]),
                            ('550', [-.01, .04, .01, .04]),
                            ('direct', [.04, .03, .0, .0])):
            z = o['arms'][arm]['series'][d]
            np.testing.assert_allclose(z['mean'], values, atol=1.e-13)
            self.assertEqual((z['child_layer'], z['branches']), (1, 64))
        z = o['arms']['550']['series'][self.delayed]
        self.assertEqual((z['child_layer'], z['branches'], z['remaining']), (2, 512, 2))
        self.assertEqual(z['by_scope']['primary']['matches']['output'], 512)
        self.assertEqual(z['by_scope']['steel']['matches']['output'], 0)
        a = o['decomposition']['whole_window']
        for k, v in (('plan_information', .05), ('execution_change', -.03), ('total_output_change', .02)):
            self.assertAlmostEqual(a[k], v)
        relative = o['contrasts']['plan_only_to_550']['scopes']['primary']['relative_gain'][1]
        self.assertGreater(relative, 0.)
        self.assertEqual(o['arms']['550']['monthly']['market']['primary']['forecast']['direction_hits']['spot'], 0)
        self.assertEqual(o['arms']['550']['branches']['primary']['days_any']['stock'], 0)
        self.assertEqual(json.loads(json.dumps(o, allow_nan=False)), o)

    def test_shared_opening_has_separate_target_announcements_and_failure(self):
        co_opening, _ = m.market.opening(self.delayed)
        sibling, = [d for d in self.info[co_opening]['dates'] if d != self.delayed]
        self.panel[self.delayed]['g'] = -.1
        complete = self.score()['decomposition']['monthly']
        self.assertAlmostEqual(complete[sibling]['announced_plan'], .03)
        self.assertAlmostEqual(complete[self.delayed]['announced_plan'], -.1)
        self.missing.add((self.delayed, 2))
        o = self.score()
        self.assertEqual(o['coverage']['missing'][self.delayed]['missing_update_pairs'], [2])
        self.assertIn(sibling, o['coverage']['dates'])
        self.assertNotIn(self.delayed, o['coverage']['dates'])
        self.assertTrue(all(row['monthly']['n'] == 21 for row in o['arms'].values()))
        self.assertNotIn(self.delayed, o['decomposition']['monthly'])

    def test_one_updated_coordinate_and_correct_publication(self):
        x, v, X, V = self.loader(self.first, 0)
        j = 1
        g = self.panel[self.first]['g']
        X[0][0, 12] += 1.
        with self.assertRaises(AssertionError):
            m.pair(self.t, (x, v, X, V), j, g)
        X[0][0, 12] -= 1.
        with self.assertRaises(AssertionError):
            m.pair(self.t, (x, v, X, V), j, g+.1)
        with self.assertRaisesRegex(ValueError, 'target-rooted forest'):
            m.pair(self.t, (x, v, X[1:], V[1:]), j, g)

    def test_original_pair_means_must_match_signed_547(self):
        self.old['series'][self.first]['mean'][0] += .02
        with self.assertRaises(AssertionError):
            self.score()

    def test_public_projection_only_releases_whole_window_counts_and_signs(self):
        o = self.score()
        private = deepcopy(o)
        private['baseline'].append('PRIVATE_FINGERPRINT')
        private['market'][self.first]['g'] = 123456789.01
        public = m.summary(private)
        self.assertEqual(public, m.summary(o))
        self.assertEqual(public['common_months'], 22)
        self.assertEqual(public['decomposition'], dict(plan_information='positive', execution_change='negative',
                                                      total_output_change='positive'))
        self.assertEqual(public['arms']['550']['scopes']['steel']['days_any_branch']['output'], 0)
        self.assertEqual(public['arms']['550']['scopes']['primary']['days_all_branches']['output'], 22)
        def safe(obj):
            if isinstance(obj, dict):
                return all(safe(member) for member in obj.values())
            return type(obj) is int or obj in (None, 'positive', 'negative', 'zero')
        self.assertTrue(safe(public))
        m.report.validate_counts(public)
        data = json.dumps(public, allow_nan=False)
        for v in (*m.seq.DAYS, 'PRIVATE_FINGERPRINT', '123456789.01'):
            self.assertNotIn(v, data)
        self.missing = {(d, n) for d in m.seq.DAYS[5:] for n in m.informed.PAIRS}
        out = m.summary(self.score())
        self.assertIsNone(out['common_months'])
        self.assertIsNone(out['arms'])
        self.assertIsNone(out['decomposition'])
