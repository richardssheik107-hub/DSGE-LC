"""Portable certificates, scope, synthetic order cohorts and reaction contrasts."""
from copy import deepcopy
from itertools import permutations
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_joint as dj, dispatch_contrast as dc
from scripts.lc_evidence import dispatch_tail as tail, route_dimension as rd, dispatch_sampling as sm
from scripts.lc_evidence.record import read

dr = tail.dr
dm = dc.dm


class DispatchChecks(unittest.TestCase):
    def test_records_separate_stress_and_ordinary(self):
        a = dj.validate(read(dj.OUT))
        z = dr.validate(read(dr.OUT))
        t = tail.validate(read(tail.OUT))
        for name in dj.NAMES:
            x,y = a['cases'][name],z['cases'][name]
            self.assertTrue(x['accepted'])
            self.assertEqual(x['policy'],y['policy'])
            self.assertEqual(t['cases'][name]['policy'],x['policy'])
            self.assertFalse(y['accepted'])
            for g in ('matched','second'):
                score = x['groups'][g]['score']
                for scope in score['ranges'].values():
                    self.assertEqual(scope['below'],dj.PLAN['paths'][g])
                self.assertLess(score['chain']['now'],0)
            self.assertEqual(t['cases'][name]['without_bond_drift']['failed'],[])
        self.assertFalse(a['formal_estimation'])
        self.assertEqual(sum(z['cases'][name]['groups']['turn']['failed_rows']
                             for name in dj.NAMES),64)
        self.assertEqual(sum(len(t['cases'][name]['original']['failed']) for name in dj.NAMES),64)

    def test_reject_inconsistent_records(self):
        for key in ('passed','peak','score','duplicate','name'):
            v = read(dj.OUT)
            g = v['cases']['mica']['groups']['matched']
            if key=='passed':
                g['passed'] -= 1
            elif key=='peak':
                g['peak'] = .01
            elif key=='score':
                g['score']['cash']['payment_share'][1] += .1
            elif key=='duplicate':
                v['cases']['pool']['policy'] = v['cases']['mica']['policy']
            else:
                v['cases']['unknown'] = v['cases'].pop('pool')
            with self.assertRaises(ValueError):
                dj.validate(v)
        v = read(dr.OUT)
        v['cases']['pool']['accepted'] = True
        with self.assertRaises(ValueError):
            dr.validate(v)

    def test_known_orders_and_billing(self):
        for r,e in [(0.,.25),(.25,.25),(.5,.5)]:
            c = np.arange(3.,72.)[None,:]
            due = (1-r)*np.roll(c,1)+r*np.roll(c,2)
            z = dict(c=c,due=due,due_next=np.roll(due,-1),point_price=c*.15,advance_price=c*.2)
            receipt,entries = dj.cash(z,e,r,.99)
            self.assertEqual(len(entries),67)
            self.assertAlmostEqual(receipt['arrival_months'],1+r)
            self.assertAlmostEqual(entries[0]['advance2'],3*r*e*4*.2/.99)
            self.assertAlmostEqual(entries[0]['at_delivery1'],3*(1-r)*(1-e)*4*.15)
            bad = deepcopy(z)
            bad['due_next'][0,30] += .1
            with self.assertRaises(ValueError):
                dj.cash(bad,e,r,.99)

    def test_relaxed_capacity_has_no_double_count(self):
        m = SimpleNamespace(loss=1.,late=.25)
        q = np.ones((2,69))
        z = dict(q=q,inv=.1*q,physical=.2*q,c=.4*q,due_next=.4*q)
        v = dj.backlog(z,m,{'a':np.array([.59]*15+[.61,.62])})
        self.assertAlmostEqual(v['next_mean'],.5)
        self.assertAlmostEqual(v['all_mean'],.6)
        self.assertEqual(v['surveys']['a']['min_misses'],2)
        a,b = np.array([1.,4.,4.,8.]),np.array([5.,2.,9.,3.])
        direct = min(sum(a>np.array(p)) for p in permutations(b))
        self.assertEqual(dj.unmatched(a,b),direct)

    def test_probe_changes_only_specified_coordinates(self):
        a = np.arange(16*21,dtype=float).reshape(16,21)
        center = np.ones(21)
        original,rest,only = tail.probes(a,center)
        np.testing.assert_array_equal(rest+only,a+center)
        np.testing.assert_array_equal(original,a)
        np.testing.assert_array_equal(only[:,11:14],a[:,11:14])
        np.testing.assert_array_equal(rest[:,11:14],1.)
        first,turn = [v for _,v in dr.tapes()]
        np.testing.assert_array_equal(first[:,:34],turn[:,:34])
        np.testing.assert_array_equal(15-first[:,34:],turn[:,34:])

    def test_public_comparisons(self):
        a = dj.validate(read(dj.OUT))
        prior = rd.validate(read(rd.OUT))
        z = dm.validate(read(dm.OUT))
        sim = sm.validate(read(sm.OUT))
        self.assertAlmostEqual(a['market']['route']['ratio'],z['target_ratio'])
        for name,value in z['cases'].items():
            self.assertAlmostEqual(value['total'],sim['cases'][name]['at_expected_covariance'][0])
            self.assertLess(value['price_quantity']['upper'],1.e-10)
            self.assertGreater(value['timing']['lower'],value['no_serial']['upper'])
            self.assertGreater(value['leave_lower'],0.)
        for t in ('matched','second'):
            self.assertLess(a['cases']['pool']['groups'][t]['score']['toll_span'][-1],
                            prior['result']['main']['toll']['mica'])

    def test_relative_response_identity(self):
        # Non-diagonal instantaneous covariance between relative ore innovations.
        rng = np.random.default_rng(402)
        g = rng.normal(size=(8,6))
        p = g+.05*rng.normal(size=g.shape)
        q = -.5*g+.1*rng.normal(size=g.shape)
        a = np.eye(8)-np.ones((8,8))/8
        _,k = dc.slope(g,np.stack((p,q),axis=2),a)
        R = rng.normal(size=(3,3))
        z = np.array([1.,-1.,0.])@R
        w = np.array([.4,.35,.25])@R
        cross = sum(np.sum((a@g*u)*(a@(q+k*p)*v)) for u,v in zip(z,w))
        self.assertAlmostEqual(cross,0.)
        prior = dc.validate(read(dc.OUT))
        for item in prior['results'].values():
            self.assertLess(item['pairs']['sc-mica']['leave_max'],0.)
            self.assertGreater(item['pairs']['mica-salt']['leave_min'],0.)

    def test_rounding_envelope(self):
        rng = np.random.default_rng(2517)
        levels = rng.uniform(500,3000,(28,3))
        x,dx = dc.measurements(levels,5.)
        xt,unused = dc.measurements(levels+rng.uniform(-5,5,(28,3)),0.)
        self.assertTrue((abs(xt-x)<=dx[:,:3]).all())
        v = x[:,0]+.3*x[:,1]
        w = v+rng.uniform(-.01,.01,len(v))
        bound = dc.lower_bound(x[:,0],v,np.linalg.norm(dx[:,0]),np.linalg.norm(w-v))
        self.assertLessEqual(bound,abs(xt[:,0]@w)/(np.linalg.norm(xt[:,0])*np.linalg.norm(w)))
