"""Synthetic #546 checks of plan timing, full twin support, and disclosure."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_informed_score as m
from tests.test_lc_delivery_history_market import Tree, inputs, legacy, panel


def root(t, cover, shock, fraction):
    if fraction != 1.:
        raise AssertionError('Only a full arrival is authorized')
    a = np.zeros(t.ns)
    a[0], a[17], a[18] = shock, -1., cover*t.m.c0.q
    return a


def tree_data(t, cover, n):
    x = [root(t, cover, 2*n+1, 1.)[None, :]]
    x[0][0, 17] = t.m.c0.q*np.exp(.03)
    v = []
    for j in range(5):
        count = len(x[j])
        spot = np.full(count, np.exp(.05*j))
        q = np.full(count, 2.*np.exp(.02*j))
        h = np.full(count, np.exp(-.02*j))
        f = spot*np.exp(.03*j)
        v.append(np.column_stack((spot, q, h, f, np.zeros((count, 28)))))
        if j < 4:
            z = dict(physical=h)
            x.append(t.move(x[j], z).reshape(-1, t.ns))
    return x, v


class InformedScoreTest(unittest.TestCase):
    def setUp(self):
        self.tree = Tree()
        self.tree.m.prob = np.full(16, 1/16)
        self.data = inputs()
        for opening, item in self.data.items():
            item['first'] = m.market.month_offset(opening, 1)
        self.extra = '2026-06'
        self.data[self.extra] = dict(first='2026-07', dates=['2026-08'], amount=.25)
        self.panel = panel()
        self.visits = []
        self.missing = set()
        self.first = m.seq.DAYS[0]
        self.delayed = m.seq.news.DELAYED
        self.shared, _ = m.market.opening(self.delayed)
        self.omit = (set(), {self.first})
        fs = patch.object(m, 'fingerprints', return_value={})
        compare = patch.object(m, 'benchmarks', side_effect=lambda _: legacy(self.panel, self.omit))
        roots = patch.object(m.seq.cv.a, 'root', side_effect=root)
        for p in (fs, compare, roots):
            p.start()
            self.addCleanup(p.stop)

    def loader(self, month, n):
        self.visits.append((month, n))
        if (month, n) in self.missing:
            return None
        return tree_data(self.tree, self.data[month]['amount'], n)

    def score(self):
        return m.score(self.tree, self.loader, self.data, self.panel, 'X:/mock/personal')

    def test_all_original_targets_layers_and_counts(self):
        r = self.score()
        self.assertEqual(len(self.visits), 21*8)
        self.assertEqual(len(set(self.visits)), 21*8)
        self.assertFalse(any(month == self.extra for month, _ in self.visits))
        informed = r['models']['544']
        self.assertEqual(informed['coverage']['n'], 22)
        self.assertEqual(informed['monthly']['common']['n'], 21)
        self.assertEqual(informed['monthly']['available']['price_up_stock_down'], 22)
        first, delayed = [informed['series'][d] for d in (self.first, self.delayed)]
        self.assertEqual((first['child_layer'], first['remaining'], first['branches']), (1, 3, 64))
        self.assertEqual((delayed['child_layer'], delayed['remaining'], delayed['branches']), (2, 2, 512))
        np.testing.assert_allclose(first['mean'], [.05, .02, -.02, .03])
        np.testing.assert_allclose(delayed['mean'], [.05, .02, -.02, .06])
        self.assertEqual(informed['monthly']['available']['market']['steel']['forecast']['direction_hits']['output'], 0)
        self.assertEqual(informed['monthly']['available']['market']['primary']['forecast']['direction_hits']['output'], 22)
        self.assertNotIn(self.delayed, informed['paths']['3']['primary'])
        self.assertEqual(informed['paths']['2']['primary'][self.delayed]['all']['total'], 4096)
        self.assertEqual(r['contrasts_to_544']['489']['within_pair']['n'], 22)
        self.assertEqual(r['contrasts_to_544']['489']['common']['n'], 21)
        self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)

    def test_same_path_keeps_the_first_pair_in_every_later_layer(self):
        def opposed(month, n):
            x, v = self.loader(month, n)
            initial = .1 if n >= 4 else -.1
            # Half the first pairs rise then fall. The other half fall then rise.
            v[1][:, 0] *= np.exp(initial-.05)
            v[2][:, 0] *= np.exp(-.1)
            return x, v

        r = m.score(self.tree, opposed, self.data, self.panel, 'X:/mock/personal')
        arm = r['models']['544']
        self.assertAlmostEqual(arm['series'][self.first]['mean'][0], 0.)
        path = arm['paths']['2']['primary'][self.first]['spot']
        self.assertTrue(path['marginal'])
        self.assertFalse(path['full'])
        self.assertEqual((path['matches'], path['total']), (0, 512))

    def test_missing_twin_marks_both_targets_of_one_opening(self):
        self.missing.add((self.shared, 3))
        r = self.score()
        arm = r['models']['544']
        self.assertEqual(arm['coverage']['n'], 20)
        self.assertEqual(set(arm['coverage']['missing']), set(self.data[self.shared]['dates']))
        for reason in arm['coverage']['missing'].values():
            self.assertEqual(reason['missing_pairs'], [3])
        self.assertEqual(r['openings'][self.shared]['accepted_pairs'], 7)
        self.assertEqual(len(self.visits), 21*8)
        self.assertFalse(set(self.data[self.shared]['dates']).intersection(arm['series']))

    def test_no_matched_tree_preserves_signed_baselines(self):
        self.missing = {(mo, pair) for mo in self.data for pair in m.PAIRS}
        r = self.score()
        self.assertEqual(r['models']['544']['coverage']['n'], 0)
        self.assertEqual(r['models']['489']['coverage']['n'], 22)
        self.assertEqual(r['models']['489']['monthly']['common']['n'], 0)
        out = m.summary(r)
        self.assertIsNone(out['families'])
        self.assertIsNone(out['common_months'])
        self.assertTrue(all(v is None for v in out['chains'].values()))

    def test_wrong_root_pair_and_future_release_rejected(self):
        month = next(iter(self.data))
        item = self.data[month]
        x, _ = tree_data(self.tree, item['amount'], 4)
        with self.assertRaises(AssertionError):
            m.check_root(self.tree, month, item, self.panel, 3, x[0][0])
        other = dict(item, first=m.market.month_offset(item['first'], 1))
        with self.assertRaisesRegex(ValueError, 'first decision'):
            m.check_root(self.tree, month, other, self.panel, 4, x[0][0])
        p = dict(self.panel)
        p[item['first']] = dict(g=.31)
        with self.assertRaisesRegex(ValueError, 'previously announced'):
            m.check_root(self.tree, month, item, p, 4, x[0][0])

    def test_public_projection_ignores_private_values_and_noncommon_scores(self):
        filled = self.score()
        private = deepcopy(filled)
        private['sha256_lf'][' MOCK_PATH '] = 'MOCK_FINGERPRINT'
        private['market'][self.first]['g'] = 987654321.2
        private['models']['544']['monthly']['available']['letters'] = 'MOCK_RECORD'
        private['contrasts_to_544']['489']['within_pair']['letters'] = 'MOCK_RECORD'
        out = m.summary(private)
        self.assertEqual(out, m.summary(filled))
        self.assertEqual(out['common_months'], 21)
        self.assertEqual(out['families']['544']['price_up_stock_down'], 21)
        self.assertEqual(out['chains']['1']['common_starts'], 21)
        js = json.dumps(out, allow_nan=False)
        for target in (*m.seq.DAYS, 'MOCK_PATH', 'MOCK_FINGERPRINT', 'MOCK_RECORD', '987654321.2'):
            self.assertNotIn(target, js)
        def safe(v):
            if isinstance(v, dict):
                return all(safe(item) for item in v.values())
            return type(v) is int or v in (None, 'positive', 'negative', 'zero')
        self.assertTrue(safe(out))
