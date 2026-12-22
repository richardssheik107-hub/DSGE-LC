import copy
import unittest
from itertools import product

import numpy as np

from scripts.lc_evidence import route_capacity as cap, route_margin as r


class RouteTest(unittest.TestCase):
    def setUp(self):
        self.u = np.array([[20,50],[30,20],[40,30],[50,40]])
        self.x = np.zeros((4,6))
        self.x[:,3:] = np.array([0.,1.,5.,1.])[:,None]
        self.y = np.arange(4)>=2

    def test_pair_bound(self):
        x = np.array([[0.,0.,0.,3.,3.,3.],[0.,0.,0.,0.,0.,0.]])
        u = np.array([[30,52],[33,49]])
        i,j = r.contrasts(u,[True]*2)
        self.assertEqual((list(i),list(j)),([1],[0]))
        self.assertAlmostEqual(r.joint(x,u),1.5)
        self.assertAlmostEqual(r.evaluate(x,i,j)['separate'],1.5)
        self.assertEqual(len(r.contrasts(u,[True]*2,rounding=1.5)[0]),0)
        self.assertEqual(len(r.contrasts(self.u,[True,False,False,True],True)[0]),0)

    def test_cost_sign_and_calendar(self):
        data = [{'month':str(i).zfill(7),'cpi':2.} for i in range(4)]
        raw = {k['month']+'-01':np.array([i+2.,i+5.,20.,11.]) for i,k in enumerate(data)}
        raw[data[-1]['month']+'-02'] = np.array([2.,12.,np.nan,np.nan])
        np.testing.assert_allclose(r.invoices(raw,data,'cost','average')[1],[-5,-4,-3,8,7,6])
        self.assertEqual(r.invoices(raw,data,'cost','own')[1,3],10.)
        self.assertEqual(r.invoices(raw,data,'profit','real')[1,3],-5.5)

    def test_annual_shift(self):
        u = np.array([[40,32],[45,30]])
        x = np.zeros((2,6))
        x[0,3:] = 6.
        for key in ['within','intercept']:
            self.assertAlmostEqual(r.joint(x,u,.5,key,np.array([2024,2025])),0.)
        self.assertAlmostEqual(r.joint(x,u,.5,'invoice',np.array([2024,2025])),3.)

    def test_cycle(self):
        # All pairwise reversals pass. The longer cycle costs 3/4 per month.
        self.assertEqual(r.evaluate(self.x,*r.contrasts(self.u,[True]*4))['opposite'],0)
        self.assertAlmostEqual(r.joint(self.x,self.u),.75)
        self.assertAlmostEqual(r.joint(self.x+6123,self.u),.75)
        self.assertAlmostEqual(r.joint(self.x[::-1],self.u[::-1]),.75)
        with self.assertRaises(ValueError):
            r.joint_bound(self.x,np.ones((4,4,2),bool))

    def test_invoices(self):
        diff = np.array([[2.,0.,2.,0.,2.,0.]])
        self.assertAlmostEqual(r.lower(diff,False),1.)
        self.assertAlmostEqual(r.lower(diff,True),0.)
        self.assertIsNone(r.lower(np.empty((0,6)),False))

    def test_physical_and_ties(self):
        grid = cap.knots(self.u[:,0],self.y)
        self.assertEqual(grid[0],cap.Fraction(99,200))
        self.assertEqual(grid[-1],cap.Fraction(200,59))
        ratio = cap.Fraction(79,61)
        self.assertIn(ratio,grid)
        self.assertFalse(cap.ordering(self.u[:,0],self.y,ratio)[2,1])
        self.assertTrue(cap.ordering(self.u[:,0],self.y,ratio,True)[2,1])
        with self.assertRaises(ValueError):
            cap.ordering(self.u[:,0],self.y,cap.Fraction(1,4))

    def test_branches_against_grid(self):
        for touch in (False,True):
            grids = [cap.split(cap.knots(c,self.y),touch) for c in self.u.T]
            accepted = []
            for s,m in product(*grids):
                order = np.stack([cap.ordering(c,self.y,t,touch)
                                  for c,t in zip(self.u.T,[s,m])],axis=2)
                if r.joint_bound(self.x,order)<=r.TOL:
                    accepted.append(max(grids[0][s],grids[1][m]))
            got = cap.search(self.x,self.u,self.y,'both',touch)
            self.assertAlmostEqual(got['distance'],float(min(accepted)))

    def test_evidence(self):
        v = r.validate(r.read(r.OUT))
        recent = v['cases']['recent_cost_average']
        self.assertEqual((recent['all']['opposite'],recent['all']['n']),(42,77))
        self.assertGreater(recent['omit_min'],4800.)
        self.assertGreater(recent['joint'],recent['all']['separate'])
        self.assertEqual(v['grades']['rank_disagree'],[0,39])
        bad = copy.deepcopy(v)
        bad['cases']['recent_cost_average']['joint'] = 0.
        with self.assertRaises(ValueError):
            r.validate(bad)
        w = cap.validate(r.read(cap.OUT))
        self.assertIsNone(w['results']['profit_touch']['both']['distance'])
        self.assertAlmostEqual(w['results']['cost_touch']['both']['distance'],16/87)
        self.assertEqual(w['results']['cost']['both']['distance'],.16)
        self.assertGreater(w['within']['profit_touch']['fixed'],15.)
        w['results']['cost']['both']['distance'] = .2
        with self.assertRaises(ValueError):
            cap.validate(w)
