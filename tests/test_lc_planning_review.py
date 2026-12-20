import unittest
from copy import deepcopy
from itertools import product

import numpy as np

from scripts.lc_evidence import information_blocks as ib, forecast_variance as fv
from scripts.lc_evidence.record import read

pr,sc = ib.pr,ib.sc


class PlanningTest(unittest.TestCase):
    def test_schedule_and_execution_do_not_share_hidden_signs(self):
        t = 0.99/(0.99+2.)
        load = np.zeros((69,21,4))
        load[:,0,:3] = np.power(.4,np.arange(69))[:,None]
        q = np.power(.8,np.arange(70))[:,None]*np.array([1.,.7,-.5])
        load[:,1,:3] = q[:-1]
        load[:,4,:3] = q[:-1]+t*np.diff(q,axis=0)
        r = dict(case=dict(known=[0],ratio=1.,organize=1.),target=t,announced=(1+t)*.5)
        _,l,y,S,R,G,u = pr.extract(load,r,.99)
        np.testing.assert_allclose(R-.5*(S+G),u*np.array([.5,0.,0.]),atol=1.e-12)
        np.testing.assert_allclose(G+u,y)
        np.testing.assert_allclose(l*u,0.)
        load[34,4,0] += .001
        with self.assertRaisesRegex(ValueError,'First schedule'):
            pr.extract(load,r,.99)

    def test_same_expenditure_once(self):
        z = dict(extra=np.array([.5]),next_bonds=np.zeros((1,4)),bond_price=np.array([.9]),
                 raw_bond_sum=np.array([0.]))
        sc.charge(z,np.array([.009]))
        self.assertAlmostEqual(z['extra'][0],.509)
        np.testing.assert_allclose(z['next_bonds'][0],[0.,-.01,0.,.01])
        self.assertAlmostEqual(z['raw_bond_sum'][0],-.01)

    def test_mask(self):
        self.assertTrue(ib.mask([0],'free').all())
        np.testing.assert_array_equal(ib.mask([],'separated'),np.ones((3,3)))
        np.testing.assert_array_equal(ib.mask([0],'separated'),[[1,0,0],[0,1,1],[0,1,1]])
        np.testing.assert_array_equal(ib.mask([0,1,2],'diagonal'),np.eye(3))

    def test_cost_coefficient_and_blend(self):
        u = list(sc.designs())
        self.assertEqual(len(u),864)
        first = sc.Planned(u[114])
        second = sc.Planned(u[116])
        self.assertEqual(first.blend,0.)
        self.assertEqual(second.blend,.5)
        self.assertAlmostEqual(first.p.beta/(first.p.beta+.25),first.target_share)
        self.assertAlmostEqual(second.p.beta/(second.p.beta+.5),second.target_share)
        self.assertEqual(second.hidden,[3])
        self.assertAlmostEqual(first.k,2.*second.k)

    def test_interval_covers_extreme_choices(self):
        y,f = np.array([.1,-.1,.2]),np.array([.12,-.16,.19])
        for width in (0.,.002,.04):
            low,hi = fv.bound(y,f,y-width,y+width,f-width,f+width)
            for sign in product([-1.,1.],repeat=6):
                z = np.array(sign)*width
                self.assertGreaterEqual(fv.rule(y+z[:3],f+z[3:]),low-1.e-12)
            self.assertLessEqual(low,hi+1.e-12)
            if not width:
                self.assertAlmostEqual(low,fv.rule(y,f))

    def test_supplied_cases(self):
        v = pr.validate(read(pr.OUT))
        self.assertEqual(v['safety']['failed'],864*16)
        self.assertEqual(sum(a['D'] for a in v['windows']['all']['blocks']),9)
        with self.assertRaises(ValueError):
            pr.validate(dict(v,errors=1))

    def test_nested_information(self):
        v = ib.validate(read(ib.OUT))
        all_dates = v['windows']['all']
        self.assertLess(all_dates['restrictions']['separated']['gap']['actual_dates']['maximum'],
                        all_dates['target'])
        self.assertEqual([z['id'] for z in v['rechecks']],[595])
        b = deepcopy(v)
        b['windows']['all']['restrictions']['separated']['distances']['6']['upper'] = 0.
        with self.assertRaises(ValueError):
            ib.validate(b)

    def test_forecast_dates(self):
        v = fv.validate(read(fv.OUT))
        self.assertEqual(v['data']['physical_all']['observed']['n'],18)
        self.assertEqual(v['data']['book_issued']['observed']['n'],26)
        self.assertEqual(v['data']['book_all']['observed']['n'],28)
        with self.assertRaises(ValueError):
            fv.validate(dict(v,paths=1))
