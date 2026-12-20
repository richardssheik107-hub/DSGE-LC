"""Calendar, information-set and equation checks on a single synthetic design."""
from itertools import product
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import linked_news as news


SIGNS = np.array(list(product((-1., 1.), repeat=4)))


def arrivals(queue, innovations, ns):
    """Advance the news queue from empty, using inherited arrivals before new news."""
    tail = np.zeros(len(queue['S']))
    out = []
    for eps in innovations:
        impact = queue['B'] @ eps
        out.append(impact[:ns]+queue['R'] @ tail)
        tail = queue['S'] @ tail + impact[ns:]
    return np.array(out)


class LinkedCalendarTests(unittest.TestCase):
    def setUp(self):
        self.m = SimpleNamespace(ns=9, scale=np.array([2., .5, 5., 4.]),
                                 p=SimpleNamespace(shock_scales=[.2, .3, .4, .5]))
        self.gain = np.array(self.m.p.shock_scales)/self.m.scale

    def test_only_the_arrival_rule_varies_over_matched_designs(self):
        anchor = list(news.cc.sr.designs())
        ids = [i for i, v in enumerate(anchor) if v['schedule'] == 'current']
        self.assertEqual(len(ids), 144)
        self.assertEqual(news.PLAN['weight'], 1/np.sqrt(2))
        expected = [dict(anchor[i], organize=0., source=s, wait=t, reference=i)
                    for s, t in product((0, 1), (0, 1, 3)) for i in ids]
        self.assertEqual(len(expected), 864)
        self.assertEqual(list(news.designs()), expected)

    def test_direction_delay_scaling_and_empty_queue(self):
        eps = SIGNS[[7, 4, 12, 10, 2, 6, 15, 0]]
        for s, t in product((0, 1), (0, 1, 3)):
            j = 1-s
            q = news.schedule(self.m, s, t, .6)
            received = arrivals(q, eps, self.m.ns)
            target = eps.copy()
            target[:, j] *= .8
            target[t:, j] += .6*eps[:len(eps)-t, s]
            np.testing.assert_allclose(received[:, :4]/self.gain, target, atol=1e-14)
            np.testing.assert_array_equal(received[:, 4:], 0.)
            np.testing.assert_array_equal(np.stack(q['weights']), q['flow'].transpose(1, 0, 2))
            # One isolated announcement is spent exactly once, at t+delay.
            pulse = np.zeros((6, 4))
            pulse[0, s] = 1.
            y = arrivals(q, pulse, self.m.ns)[:, :4]/self.gain
            np.testing.assert_allclose(y[:, s], np.eye(6)[0])
            np.testing.assert_allclose(y[:, j], .6*np.eye(6)[t])
        for bad in [(2, 0, .2), (0, -1, .2), (1, 1.5, .2), (1, 3, -.2), (1, 3, 1.)]:
            with self.assertRaisesRegex(ValueError, 'Timing'):
                news.schedule(self.m, *bad)

    def test_marginal_variance_does_not_imply_binary_arrivals(self):
        # Exact enumeration of two independent four-sign draws. Delayed incidence
        # uses independent initial and terminal signs even for a three-month wait.
        a, b = np.repeat(SIGNS, 16, axis=0), np.tile(SIGNS, (16, 1))
        w = news.PLAN['weight']
        for s, delay in product((0, 1), (0, 1, 3)):
            j = 1-s
            q = news.schedule(self.m, s, delay, w)
            V = b @ q['flow'][0].T
            if delay:
                self.assertAlmostEqual(np.var(V[:, j]), 1-w*w)
                V += a @ q['flow'][delay].T
            cov = (V.T@V)/len(V)
            target = np.eye(4)
            if delay:
                self.assertAlmostEqual(np.mean(V[:, j]*a[:, s]), w)
                self.assertAlmostEqual(np.mean(V[:, s]*a[:, j]), 0.)
            else:
                target[s, j] = target[j, s] = w
            np.testing.assert_allclose(cov, target, atol=1e-14)
            np.testing.assert_allclose(V.mean(0), 0., atol=1e-14)
            support, counts = np.unique(np.round(V[:, j], 12), return_counts=True)
            np.testing.assert_allclose(support, [-np.sqrt(2.), 0., np.sqrt(2.)])
            np.testing.assert_array_equal(counts, [64, 128, 64])
            # Source and both untouched innovation streams keep their original signs.
            keep = [k for k in range(4) if k != j]
            np.testing.assert_array_equal(V[:, keep], b[:, keep])

    def test_two_successive_target_arrivals_have_independent_marginals(self):
        # At dates 0 and d the cost and demand signs from date 0 can both appear,
        # but the two target arrivals use distinct primitive coordinates at date 0.
        old, now, future = np.array(list(product(SIGNS, repeat=3))).transpose(1, 0, 2)
        for s, delay in product((0, 1), (1, 3)):
            q = news.schedule(self.m, s, delay, news.PLAN['weight'])
            load, tail = q['flow'][0, 1-s], q['flow'][delay, 1-s]
            first = np.round(now@load+old@tail, 12)
            later = np.round(future@load+now@tail, 12)
            p = np.array([.25, .5, .25])
            _, counts = np.unique(np.column_stack((first, later)), axis=0, return_counts=True)
            np.testing.assert_allclose(counts.reshape(3, 3)/len(first), np.outer(p, p))

    def test_zero_link_matches_diagonal_calendar_for_every_delay(self):
        eps = SIGNS[[1, 14, 5, 2, 9, 8, 7]]
        original = news.lead.queue(self.m, 'current')
        for s, t in product((0, 1), (0, 1, 3)):
            q = news.schedule(self.m, s, t, 0.)
            np.testing.assert_array_equal(arrivals(q, eps, self.m.ns),
                                          arrivals(original, eps, self.m.ns))
            np.testing.assert_array_equal(q['flow'][0], np.eye(4))
            np.testing.assert_array_equal(q['flow'][1:], 0.)


class LinkedTangentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Three small linear solves, all with the same underlying cost and information design.
        cls.case = next(c for c in news.designs()
                        if c['reference'] == 115 and c['source'] == 1 and c['wait'] == 3)
        cls.base = dict(list(news.cc.sr.designs())[115], organize=0.)
        cls.original = news.sc.solve(cls.base)
        cls.zero = news.solve(cls.case, 0.)
        cls.shared = news.solve(cls.case, news.PLAN['weight'])

    def test_zero_link_recovers_original_controls_and_hedges(self):
        m0, _, s0, g0, _ = self.original
        m, q, s, g, _ = self.zero
        self.assertEqual(m.p, m0.p)
        self.assertEqual(m.extra, 0.)
        np.testing.assert_array_equal(m.center, m0.center)
        np.testing.assert_allclose(s['holdings'], s0['holdings'], atol=1e-10, rtol=0.)
        np.testing.assert_allclose(g['H'][:, m.ns:-4], 0., atol=1e-12)
        # The inert queue still has three coordinates. Compare economic outcomes.
        u, v = g0['B'], g['B']
        for _ in range(8):
            np.testing.assert_allclose(g0['H']@u, g['H']@v, atol=1e-10, rtol=0.)
            u, v = g0['A']@u, g['A']@v
        self.assertEqual(q['S'].shape, (3, 3))

    def test_public_future_arrival_is_not_an_early_realization(self):
        m, _, _, g, _ = self.shared
        self.assertEqual(m.p, self.original[0].p)
        self.assertEqual(m.p.shock_scales, (.01,)*4)
        # The cost sign enters today's queue; its direct demand incidence is three months later.
        x = g['B'][:, 1]
        prev = np.zeros(4)
        for h in range(6):
            states = x[:4]*m.scale[:4]
            flow = (states-prev*m.p.shock_persistence)/m.p.shock_scales
            target = np.zeros(4)
            if h == 0:
                target[1] = 1.
            if h == 3:
                target[0] = news.PLAN['weight']
            np.testing.assert_allclose(flow, target, atol=1e-12)
            prev, x = states, g['A']@x
        self.assertGreater(np.linalg.norm(g['H'][:, m.ns]), 1e-10)
        np.testing.assert_array_equal(g['B'][-4:], np.eye(4))

    def test_revision_sees_only_the_specified_primitive_sign(self):
        m, _, s, g, _ = self.shared
        self.assertEqual(self.case['known'], [0])
        self.assertEqual(m.hidden, [1, 2, 3])
        impact = m.eps @ g['B'].T
        x, z = news.sc.levels(m, s, g, impact)
        for sign in (-1., 1.):
            idx = m.eps[:, 0] == sign
            self.assertEqual(sum(idx), 8)
            # The tangent projects log output. This equality is specific to the level map.
            forecast = np.exp(np.log(z['q'][idx]).mean())
            np.testing.assert_allclose(z['revision'][idx], .5*(x[idx, 17]+forecast),
                                       atol=1e-13, rtol=0.)
            self.assertGreater(np.ptp(z['q'][idx]), 1e-8)
        np.testing.assert_allclose(z['revision']+z['execution'], z['q'])

    def test_original_equation_derivative_is_not_a_full_scale_pass(self):
        m, q, s, g, checks = self.shared
        tape = np.random.default_rng(324).integers(16, size=(3, 69))
        with patch.object(news, 'solve', return_value=self.shared):
            info, pulse = news.trial(self.case, tape, news.PLAN['weight'])
        self.assertEqual(pulse.shape, (69, 21, 4))
        np.testing.assert_allclose(pulse[:, 15:18].sum(1), pulse[:, 1], atol=1e-12)
        raw = abs(news.sc.raw(m, q, s, g, self.case, 1.))
        self.assertEqual(raw.shape[0], 16)
        self.assertLess(info['raw']['derivative'], news.PLAN['limit'])
        self.assertEqual(info['raw']['failed'], int(np.sum(raw.max(1)>news.PLAN['limit'])))
        self.assertAlmostEqual(info['raw']['peak'], float(raw.max()))
        self.assertGreater(info['raw']['failed'], 0)
        self.assertLess(max(checks['direct'], checks['qz'], checks['linear']), news.PLAN['limit'])


if __name__ == '__main__':
    unittest.main()
