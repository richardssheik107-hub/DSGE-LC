"""Portable mathematical and single-model checks. No licensed data required."""
import copy
import unittest
from itertools import product

import numpy as np

from scripts.lc_evidence import queued_availability as q
from scripts.lc_evidence.record import read


class Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = q.validate(read(q.OUT))

    def test_separators_and_support(self):
        self.assertEqual(len(self.v['cases']),4)
        for key,pair in self.v['cases'].items():
            for period in q.PERIODS:
                observed = self.v['sessions'][period]['common_last'][-1][q.Q]
                now = pair['plants']['periods'][period]['support']
                later = pair['joint']['periods'][period]['support']
                if period=='short':
                    self.assertLess(now['upper']['upper'],observed)
                    self.assertLess(observed,later['upper']['upper'])
                    self.assertGreater(observed,-later['neg_lower']['upper'])
                else:
                    self.assertGreater(-later['neg_lower']['upper'],observed)
                    self.assertLess(observed,now['upper']['upper'])
        for name,d in self.v['cuts'].items():
            self.assertLess(max(d['same_day']+d['to_expiry']),d['lower'])
            self.assertEqual(len(d['by_case']),4 if name=='scale' else 15)

    def test_direct_joint_witness(self):
        observed = self.v['sessions']['short']
        t = np.array(observed['common_last'][-1])
        for pair in self.v['cases'].values():
            item = pair['joint']['periods']['short']
            g = np.array(item['moments'])
            pi = q.geom.weights(item['example'],51)
            # From spot shares back to nonnegative primitive variances.
            level = (pi/g[:,q.P])@g
            np.testing.assert_allclose(level[q.FIELDS['three']],t[q.FIELDS['three']],atol=1.e-9)
            self.assertGreater(min(pi[:3]),0.)
            self.assertGreater(min(level[q.PB],level[q.PR],-level[q.QR]),0.)
            self.assertGreater(-item['support']['neg_ps']['upper'],0.)
            self.assertGreater(-item['support']['neg_pb']['upper'],t[q.PB])
            self.assertLess(item['distance']['free']['routes']['bounds'][1],0.)
            for name in q.SOURCES:
                self.assertLess(observed[name][-1][q.PS],0.)

    def test_conditional_bounds_not_marginal_weights(self):
        # A nonnegative price share is not an unscaled innovation variance.
        t = np.array(self.v['sessions']['short']['common_last'][-1])
        item = self.v['cases'][q.KEYS[0]]['joint']['periods']['short']
        g = np.array(item['moments'])
        h = q.am.normalized(g)
        z = q.geom.weights(item['example'],51)
        self.assertGreater(abs((z@g)[q.Q]/(z@g)[q.P]-t[q.Q]),.1)
        for index in (q.Q,q.R,q.PQ):
            self.assertAlmostEqual(z@h[:,index],t[index],places=9)

    def test_bad_dual_and_missing_message(self):
        t = np.array(self.v['sessions']['short']['common_last'][-1])
        item = self.v['cases'][q.KEYS[1]]['joint']['periods']['short']
        for field in ('upper','distance','moments'):
            z = copy.deepcopy(item)
            if field=='upper':
                z['support']['neg_ps']['e'][0] -= .1
            elif field=='distance':
                z['distance']['free']['routes']['bounds'][1] = 0.
            else:
                z['moments'].pop()
            with self.assertRaises(ValueError):
                q.verify_one(z,t,True)

    def test_unknown_future_variance_orthogonality(self):
        # Average actual time-demeaned covariances across every sign history.
        # A finite-sample demeaning correction remains even for a fair forward.
        levels = np.array([1.,.4,-.2,.05,0.])
        histories = list(product([-1.,1.],repeat=6))
        sums = []
        for v in histories:
            price = np.convolve(v,levels)[:6]
            realized = np.diff(price)[1:]
            spread = realized-np.array(v[2:])*levels[0]
            sums.append(np.cov(spread,realized)[0,1]-np.var(spread,ddof=1))
        value = q.formula(levels[:,None,None],4)[0]
        self.assertGreater(value,0.)
        self.assertAlmostEqual(value,np.mean(sums),places=13)


class Timeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = q.KEYS[1]
        cls.solver = q.path.Tangent(cls.key,'joint')

    def test_staged_tangent(self):
        g = self.solver.responses(self.key)
        self.assertEqual(g.shape,(69,13,51))
        ref = read(q.OUT)['cases'][self.key]['joint']
        for period,dates in q.PERIODS.items():
            h = q.am.moments(g,dates)
            np.testing.assert_allclose(h,ref['periods'][period]['moments'],atol=1.e-11,rtol=1.e-8)
        self.assertLess(max(self.solver.check.values()),1.e-8)

    def test_delayed_public_notice(self):
        s = self.solver
        d = q.path.paths()
        i = 4+q.am.study.SCENARIOS.index(('mica',3,2))
        tape = np.zeros((16,q.path.N))
        tape[5,i] = 1.
        v = s.sequential(tape,d)
        self.assertEqual(np.max(abs(v[:5])),0.)
        np.testing.assert_array_equal(v[5:,-3:],d[:11,i])
        self.assertGreater(np.linalg.norm(v[5,s.m.ns:s.width]),1.e-9)
        np.testing.assert_array_equal(np.flatnonzero(v[:,-2]),[8,9])
        self.assertEqual(np.max(abs(v[:,23:25])),0.)
        self.assertEqual(np.max(abs(v[5,:s.m.ns])),0.)
        damaged = d.copy()
        damaged[-1,i,1] = .01
        with self.assertRaises(ValueError):
            s.solve(damaged)

    def test_single_demand_draw(self):
        s = self.solver
        tape = np.zeros((12,q.path.N))
        tape[3,0] = 1.
        x = s.sequential(tape,q.path.paths())[:,:25]*s.m.scale
        eps = x[:,0]-s.m.p.shock_persistence[0]*np.r_[0.,x[:-1,0]]
        expected = np.zeros(12)
        expected[3:6] = np.array([.25,.50,.25])*s.m.primitive[0]
        np.testing.assert_allclose(eps,expected,atol=1.e-14)
        np.testing.assert_array_equal(x[:3],0.)
        self.assertAlmostEqual(x[4,24],expected[5],places=13)


if __name__=='__main__':
    unittest.main()
