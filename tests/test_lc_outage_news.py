"""Local plant news, budgets, exit conditions and falsification witnesses."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import outage_support as support
from scripts.lc_evidence.record import read

study, oc, on = support.study, support.oc, support.on
oa = study.oa


class NewsMechanics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = on.News(study.FOCUS)
        cls.d = on.shock('mica', 1, 2, 12)

    def test_no_loss_recovers_benchmark(self):
        s = self.s
        m = s.m
        x = s.center[None] + .03*m.scale*np.linspace(-1., 1., m.ns)
        y = m.positive_anchor[None]*np.exp(.001*np.linspace(-1., 1., m.npositive))
        a = m.recover(x, y, s.hedge[None])
        b = on.disruption(m, x, y, s.hedge[None], np.zeros((1, 3)))
        self.assertEqual(a.keys(), b.keys())
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])

    def test_envelopes_at_unequal_loads(self):
        s = self.s
        m = s.m
        d = np.array([[.015, -.008, .003]])
        x = s.center[None].copy()
        x[0, 20:23] += [.001, -.002, .0015]
        y = m.positive_anchor[None].copy()
        y[0, 19:22] += [-.002, .001, .0015]
        def recover(v):
            today, controls = x.copy(), y.copy()
            today[0, 6] += v[0]
            today[0, 9:11] += v[1:3]
            controls[0, 19:22] += v[3:6]
            today[0, 20:23] += v[6:9]
            return on.disruption(m, today, controls, s.hedge[None], d)
        z = recover(np.zeros(9))
        u = oa.route_ledger(m, x, z, d)
        self.assertLess(u['error'], 1.e-12)
        def bill(v):
            return recover(v)['cq'][0]
        step = 1.e-6
        slopes = [(bill(v)-bill(-v))/(2*step) for v in step*np.eye(9)]
        expected = np.r_[-u['rent'][0]*np.r_[1., m.p.ramp_weights], m.shares*u['entry'][0],
                         -m.shares*u['change'][0]]
        np.testing.assert_allclose(slopes, expected, atol=1.e-9, rtol=1.e-7)
        wrong = dict(z, entry_mica=z['entry_mica']+.001)
        self.assertGreater(oa.route_ledger(m, x, wrong, d)['error'], .0009)

    def test_boundary_not_silently_clipped(self):
        d = np.array([[0., 2., 0.]])
        x, z = self.s.decode(np.zeros((1, self.s.width)), d)
        self.assertLess(oa.route_ledger(self.s.m, x, z, d)['floor'], 0.)
        with self.assertRaises(ValueError):
            on.shock('mica', 1, 4, 4)
        bad = self.d.copy()
        bad[-1, 1] = 1.
        with self.assertRaises(ValueError):
            self.s.linear(bad)

    def test_initial_states_and_forecasts(self):
        s, d = self.s, self.d
        v, g = s.linear(d)
        np.testing.assert_array_equal(v[0, :s.m.ns], 0.)
        self.assertGreater(abs(g[0, 0]), 1.e-5)
        self.assertLess(max(oa.tangent(s, v, g, d).values()), 1.e-8)
        np.testing.assert_allclose(g[:-1, 1], g[1:, 0], atol=1.e-10)
        one = s.linear(on.shock('mica', 1, 1, 12))[1]
        two = s.linear(on.shock('mica', 2, 1, 12))[1]
        np.testing.assert_allclose(one+two, g, atol=1.e-10)
        equal = s.linear(on.shock('mica', 0, 2, 12))[1]
        self.assertGreater(g[0, 3], 0.)
        self.assertLess(equal[0, 3], 0.)

    def test_nonlinear_level_and_brackets(self):
        s = self.s
        a = .001
        d = a*self.d
        plus, ledger = oa.deterministic(s, d)
        minus, _ = oa.deterministic(s, -d)
        self.assertLess(max(ledger[k] for k in ['physical', 'cash', 'raw', 'resources']), 1.e-8)
        self.assertGreater(ledger['floor'], 0.)
        np.testing.assert_allclose((plus-minus)/(2*a), s.linear(self.d)[1], atol=1.e-5)
        v = s.boundary(d)[0]
        x, z = s.decode(v, d)
        z['next_bonds'][1, 2] += .001
        z['next_bonds'][1, 3] -= .001
        self.assertGreater(oa.dual_and_cash(s.m, x, z, d)['cash'], .0009)
        with self.assertRaises(ValueError):
            s.boundary(d, limit=0)

    def test_timing_certificate_replay(self):
        v = read(support.OUT)
        audit = read(study.OUT)
        cols = [on.NAMES.index(k) for k in support.OUTPUTS]
        curves = {k: self.s.linear(on.shock(*k, study.WINDOW))[1][:10, cols] for k in study.SCENARIOS}
        name = self.s.name
        rec = v['cases'][name]
        support.check_case(name, curves, v['sample'], audit, checks=rec)
        broken = deepcopy(rec)
        broken['dated/monthly/joint_average']['gap'] += .002
        with self.assertRaises(ValueError):
            support.check_case(name, curves, v['sample'], audit, checks=broken)


class DirectionCertificates(unittest.TestCase):
    def test_timing_without_lookahead(self):
        record = {key: np.ones((10, 4)) for key in study.SCENARIOS}
        table, labels = support.window(record, 'dated')
        row = table[labels.index('mica/8/8/1')]
        np.testing.assert_array_equal(row, np.tile([0., -1., 0.], 4))
        self.assertEqual(len(labels), 60)

    def test_joint_separation(self):
        a = np.full((2, 12), 1.)
        a[:, -1] = -1.
        bounds = np.tile([[.9, 1.1]], (9, 1))
        bad = support.solve_mixed(support.joint(a, bounds))
        self.assertEqual(bad['decision'], 'outside')
        a[1, -1] = 1.
        ok = support.solve_mixed(support.joint(a, bounds))
        self.assertEqual(ok['decision'], 'inside')
        with self.assertRaises(ValueError):
            support.certify_mixed(support.joint(a, bounds), bad)

    def test_signs_are_weaker_than_proportions(self):
        a = np.array([[1., 1.], [1., 1.5]])
        self.assertEqual(oc.solve(a)['decision'], 'inside')
        bounds = np.array([[.9, 1.1], [4., 5.]])
        self.assertEqual(oc.solve(a, bounds)['decision'], 'outside')
        self.assertEqual(oc.solve(np.array([[1., 0.]]))['decision'], 'unresolved')

    def test_saved_record(self):
        v = study.validate(read(study.OUT))
        self.assertEqual(v['summary']['overall']['notice']['n'], 336)
        self.assertEqual(v['summary']['announced']['notice']['positive_free'], 252)
        rec = support.validate(read(support.OUT))
        for u in rec['cases'].values():
            self.assertEqual(u['dated/daily/joint_average']['decision'], 'outside')
            self.assertEqual(u['broad/monthly/joint_last']['decision'], 'inside')
        v['cases'][study.FOCUS]['calendar']['tests']['daily_mica']['signs']['gap'] += .03
        with self.assertRaises(ValueError):
            study.validate(v)
        rec['sample']['quantities']['daily'][-1] = [0., .1]
        with self.assertRaises(ValueError):
            support.validate(rec)
