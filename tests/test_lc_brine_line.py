"""The firm exposure example and monthly LP are checked without private input tables."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np

from scripts.lc_evidence import brine_line as b
from scripts.lc_evidence.record import read


class BrineLine(unittest.TestCase):
    def test_aggregation_endpoints(self):
        table = read(b.OUT)['quarters']
        for site in ('z','l'):
            y,h = zip(*[(q[site+'_p_ytd'],q[site+'_p_h']) for q in table[-3:]],strict=True)
            values = [a-2*c+d for a,c,d in product(*[(k-u,k+u) for k,u in zip(y,h,strict=True)])]
            point,low,high = b.quarter_change(table[-1],table[-2],site)
            self.assertEqual((low,high),(min(values),max(values)))
            self.assertEqual(point,table[-1][site+'_p']-table[-2][site+'_p'])
        with self.assertRaises(ValueError):
            b.quarter_change(table[-2],table[-3],'z')

    def test_dates_and_post_sample(self):
        table = read(b.OUT)['quarters']
        t = b.stops(table)
        self.assertEqual(t['days_full_between'],86)
        self.assertEqual(t['days_through_notice'],16)
        self.assertEqual(t['date_to_restart'],11)
        self.assertEqual(t['conditional_stocks'],[872,937,1458])
        self.assertEqual(t['post_sample'],dict(p=2787,s=4157))
        self.assertEqual(table[-1]['quarter'],'2025Q3')
        self.assertEqual(t['prelim_revision'],-180)

    def test_extrema_by_complete_small_table(self):
        # Two producers, three months. This integer transportation polytope
        # gives a small complete check against all allocations in whole units.
        y = np.array([2.,3.,2.])
        t = [{'z_p_ytd':2.,'z_p_h':0.,'l_p_ytd':4.,'l_p_h':0.}]
        vertices = [np.array([*a,*v]) for a in product(range(3),repeat=3)
                    for v in product(range(4),repeat=3)
                    if sum(a)==2 and sum(v)==4 and np.all(np.add(a,v)<=y)]
        poly = b.restrictions(t,y,'reported')
        rng = np.random.default_rng(317)
        for _ in range(8):
            c = rng.normal(size=6)
            val = np.array(vertices)@c
            for sign in (1.,-1.):
                x,checks = b.endpoint(poly,c*sign)
                self.assertAlmostEqual(float(x@c*sign),min(val*sign))
                self.assertLess(checks['gap'],b.TOL)
        with self.assertRaises(ValueError):
            b.endpoint(b.restrictions(t,y*0,'reported'),np.ones(6))

    def test_restricted_months(self):
        table = read(b.OUT)['quarters']
        c = np.zeros(66)
        c[31:33] = -1.
        x,_ = b.endpoint(b.restrictions(table,np.full(33,20000.),'no_aug_sep'),c)
        self.assertAlmostEqual(x[31]+x[32],0.)
        self.assertTrue(850<=x[30]<=852)
        y,_ = b.endpoint(b.restrictions(table,np.full(33,20000.),'reported'),c)
        self.assertGreater(y[31]+y[32],0.)

    def test_calendar_weights(self):
        g = np.random.default_rng(1331)
        q = np.exp(g.normal(size=33))
        p = np.exp(g.normal(size=33))
        salt = q*g.uniform(.1,.3,size=33)
        for design in b.DESIGNS:
            h,w = b.inner(p,q,salt,design)
            self.assertAlmostEqual(h@np.ones(33),0.)
            self.assertAlmostEqual(h@q,w@np.diff(q))
            u,_,_ = np.linalg.svd(b.routes.design(b.CALENDAR[1:],design),full_matrices=False)
            r = {'intercept':1,'month':12,'month_year':14}[design]
            x = np.diff(np.log(np.column_stack((p,q))),axis=0)
            x -= u[:,:r]@(u[:,:r].T@x)
            self.assertAlmostEqual(h@q,np.corrcoef(x.T)[0,1])

    def test_receipt(self):
        v = b.validate(read(b.OUT))
        self.assertEqual(len(v['bounds']),18)
        for key,col in [('quarters','l_p'),('bounds','salt'),('bounds','total'),('quarters','z_s_radius')]:
            copy = deepcopy(v)
            copy[key][0][col] += 1.
            with self.assertRaises(ValueError):
                b.validate(copy)
        copy = deepcopy(v)
        copy['bounds'][0]['low_check']['dual'] = .01
        with self.assertRaises(ValueError):
            b.validate(copy)
