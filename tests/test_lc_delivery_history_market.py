"""Synthetic tests of dates, lineage, score and coverage for #535."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import delivery_history_market as m


class Tree:
    ns, nu, ix, mode = 27, 32, 1, 'free'
    prob = np.full(8, 1/8)
    m = SimpleNamespace(c0=SimpleNamespace(q=2.),
                        p=SimpleNamespace(inventory_survival=.9))

    def __init__(self):
        self.nodes_seen = []

    def allocation(self, x, v):
        self.nodes_seen.append(len(v))
        spot, q, physical, forward = v[:, :4].T
        return dict(spot=spot, q=q, physical=physical, forward=forward,
                    inv=physical/2, client=physical/4, earmarked=physical/4,
                    physical_delivery=.9*x[:, 1]+q-physical, x=x)

    def move(self, x, z):
        children = np.repeat(x, 8, axis=0)
        children[:, 0] = children[:, 0]*8 + np.tile(np.arange(8), len(x))
        children[:, 1] = np.repeat(z['physical'], 8)
        return children.reshape(len(x), 8, self.ns)


def archive():
    x = [np.zeros((1, 27))]
    v = []
    for j in range(6):
        n = 8**j
        p = np.broadcast_to(np.exp(.05*j), n).copy()
        q = np.broadcast_to(2*np.exp(.02*j), n).copy()
        h = np.broadcast_to(np.exp(-.02*j), n).copy()
        if j == 2:
            shock = np.repeat(np.r_[-.02*np.ones(4), .02*np.ones(4)], 8)
            p *= np.exp(shock)
            q *= np.exp(-shock)
        forward = p*np.exp(.03*j)
        v.append(np.column_stack((p, q, h, forward, np.zeros((n, 28)))))
        if j < 5:
            child = np.zeros((n*8, 27))
            child[:, 0] = np.arange(n*8)
            child[:, 1] = np.repeat(h, 8)
            x.append(child)
    return x, v


def panel():
    return {d: dict(spot=.05, primary=.02, steel=-.02, stock=-.02, basis=.06,
                    g=.03, prev=.03, signal=.01) for d in m.seq.DAYS}


def inputs():
    info = {}
    for d in m.seq.DAYS:
        month, _ = m.opening(d)
        info.setdefault(month, dict(amount=.5, dates=[]))['dates'].append(d)
    return info


def legacy(panel_data, omit):
    c = {}
    start = m.seq.cohorts()
    for f, absent in zip(m.BASES, omit, strict=True):
        series = {}
        paths = {}
        for d in m.seq.DAYS:
            if d in absent:
                continue
            _, layer = m.opening(d)
            h = max(j for j, blocks in start.items() if any(w[0] == d for w in blocks))
            paths[d] = [np.tile([.06, -.04, -.01, .04], (8**(layer+i), 1)) for i in range(h)]
            series[d] = m.measure(paths[d][0], '', layer)
        failed = dict.fromkeys(absent, 'prior_witness_missing')
        c[f] = (dict(id=510, family=f, sha256_lf={}, cases={'i1_free': dict(series=series, missing=failed)}),
                dict(id=514, family=f, sha256_lf={}, cases={'i1_free': dict(failed=failed,
                     calendar=m.seq.results(paths, panel_data))}))
    return c


class CalendarTest(unittest.TestCase):
    def test_delayed_and_shared_boundaries(self):
        cases = inputs()
        mapped = m.calendar(cases)
        self.assertEqual(sum(len(targets) for targets in mapped.values()), 22)
        delayed = m.seq.news.DELAYED
        month, layer = m.opening(delayed)
        same_month = mapped[month]
        self.assertEqual(set(same_month.values()), {2, 3})
        self.assertEqual(layer, 3)
        self.assertEqual([len(m.seq.cohorts()[j]) for j in (1, 2, 3)], [22, 20, 17])
        self.assertNotIn(delayed, {w[0] for w in m.seq.cohorts()[3]})
        wrong = deepcopy(cases)
        wrong[month]['dates'].append(delayed)
        with self.assertRaisesRegex(ValueError, 'Unique'):
            m.calendar(wrong)
        wrong[month]['dates'] = []
        with self.assertRaisesRegex(ValueError, 'All 22'):
            m.calendar(wrong)

    def test_measurement_denominator_and_no_terminal(self):
        tree = Tree()
        x, v = archive()
        v[0][0, 1] = 3.
        with self.assertRaisesRegex(ValueError, 'Measured end'):
            m.levels(tree, x, v, .5, 'ratio', 1, 4)
        y = m.levels(tree, x, v, .5, 'level', 1, 4)
        self.assertEqual(set(y), {1, 2, 3, 4})
        self.assertNotIn(8**5, tree.nodes_seen)
        with self.assertRaisesRegex(ValueError, 'Nonterminal'):
            m.levels(tree, x, v, .5, 'level', 1, 5)
        x[2][8:16], x[2][:8] = x[2][:8].copy(), x[2][8:16].copy()
        with self.assertRaises(AssertionError):
            m.levels(tree, x, v, .5, 'level', 1, 4)

    def test_spot_output_stock_and_child_premium(self):
        x, v = archive()
        y = m.levels(Tree(), x, v, .5, 'ratio', 1, 4)
        changes = m.transitions(y, 2, 3)
        self.assertEqual([len(rows) for rows in changes], [64, 512, 4096])
        np.testing.assert_allclose(changes[0].mean(0), [.05, .02, -.02, .06])
        np.testing.assert_allclose(changes[1].mean(0), [.05, .02, -.02, .09])
        self.assertAlmostEqual(m.measure(changes[0], '2025-12', 2)['cov'][0][1], -.02**2)

    def test_separate_matches_cannot_create_a_path(self):
        parent = np.ones((8, 4))
        child = np.ones((64, 4))
        child[32:, :3] *= 2
        child[:, 3] = 1.1*child[:, 0]
        lower = np.repeat(child, 8, axis=0)
        lower[:256, :3] *= 2
        lower[:, 3] = 1.1*lower[:, 0]
        expected = np.ones((2, 4))
        paths = m.transitions({1: parent, 2: child, 3: lower}, 2, 2)
        result = m.seq.evaluate(paths, expected)['all']
        self.assertEqual((result['matches'], result['total']), (0, 512))
        self.assertTrue(result['marginal'])
        self.assertFalse(result['full'])


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.info = inputs()
        self.market = panel()
        self.early, self.second, *_ = m.seq.DAYS
        self.signed = legacy(self.market, ({self.early}, {self.second}))
        self.tree = Tree()
        fixtures = patch.object(m, 'fingerprints', return_value={})
        self.addCleanup(fixtures.stop)
        fixtures.start()

    def build(self, load, **kwargs):
        return m.build(self.tree, load, self.info, self.market, ix=1, mode='free',
                       denom='ratio', benchmarks=self.signed, **kwargs)

    def test_streamed_shared_opening_and_two_denominators(self):
        visits = []
        failed_month, _ = m.opening(m.seq.news.DELAYED)
        failed_dates = self.info[failed_month]['dates']
        def loader(month):
            visits.append(month)
            return None if month == failed_month else archive()
        result = self.build(loader, missing={failed_month: 'incomplete_attestation'})
        self.assertEqual(visits, sorted(self.info))
        new = result['models']['532']
        self.assertEqual(new['coverage']['status'], 'partial')
        self.assertEqual(new['coverage']['expected'], 22)
        self.assertEqual(new['coverage']['n'], 20)
        self.assertEqual(set(new['coverage']['missing']), set(failed_dates))
        self.assertTrue(all(v['reason'] == 'incomplete_attestation'
                            for v in new['coverage']['missing'].values()))
        self.assertEqual(new['monthly']['common']['n'], 18)
        self.assertEqual(new['monthly']['available']['price_up_stock_down'], 20)
        first = new['chains']['1']['scopes']['primary']['available']
        self.assertEqual(first['all']['n'], 20)
        shared = result['contrasts_to_532']['489']
        self.assertEqual(shared['within_pair']['n'], 19)
        self.assertEqual(shared['common']['n'], 18)
        base = result['models']['489']['monthly']['available']
        self.assertEqual(base['market']['primary']['direct']['direction_hits']['pqi'], 0)
        self.assertGreater(base['market']['primary']['forecast']['relative_rmse'][1], 1.)
        self.assertEqual(m.compare(result, deepcopy(result)), result)

    def test_completed_delayed_has_its_own_branch_denominator(self):
        r = self.build(lambda month: archive())['models']['532']
        delayed = m.seq.news.DELAYED
        z = r['series'][delayed]
        self.assertEqual((z['child_layer'], z['remaining'], z['branches']), (3, 2, 512))
        self.assertEqual(r['paths']['2']['primary'][delayed]['all']['total'], 4096)
        self.assertNotIn(delayed, r['paths']['3']['primary'])

    def test_empty_history_does_not_remove_signed_comparators(self):
        r = self.build({})
        self.assertEqual(r['models']['532']['coverage']['status'], 'none')
        self.assertEqual(r['models']['489']['monthly']['available']['n'], 21)
        self.assertEqual(r['models']['495']['monthly']['common']['n'], 0)
        self.assertEqual(r['models']['532']['chains']['3']['scopes']['steel']['common']['spot']['n'], 0)
        other = deepcopy(r)
        other['market'][self.early]['g'] = 0.
        with self.assertRaisesRegex(ValueError, 'A and B'):
            m.compare(r, other)

    def test_reject_cross_wired_signed_comparator(self):
        self.signed[489][0]['family'] = 495
        with self.assertRaisesRegex(ValueError, 'must match family'):
            self.build({})

    def test_model_and_actual_covariance_and_two_outputs(self):
        row = lambda p, q: dict(mean=[p, q, -.02, .06], cov=[[0., -.3, 0., 0.]]*4,
                                directions=[.0, 1., 0.], stock_down=1.)
        dates = [self.early, self.second]
        result = m.monthly({dates[0]: row(.04, .01), dates[1]: row(.06, .03)}, dates, self.market)
        self.assertAlmostEqual(result['covariance']['within'], -.3)
        self.assertAlmostEqual(result['covariance']['between'], .0001)
        self.assertAlmostEqual(result['covariance']['total'], -.2999)
        primary = result['market']['primary']
        steel = result['market']['steel']
        self.assertEqual(primary['forecast']['direction_hits']['output'], 2)
        self.assertEqual(steel['forecast']['direction_hits']['output'], 0)
        self.assertAlmostEqual(primary['direct']['relative_rmse'][0], .2)
        self.assertAlmostEqual(primary['direct']['relative_rmse'][1], .5)
