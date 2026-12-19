"""Analytic and archive tests for inherited-coordinate restrictions."""
from copy import deepcopy
from itertools import product
import unittest

import numpy as np

from model.dsge.parameters import Parameters
from scripts.lc_evidence import pre_state as p

law, ec = p.law,p.ec


class Inherited(unittest.TestCase):
    def test_exact_lattice_and_inverse(self):
        for a,b in set(law.LAW):
            for n in range(1,8):
                values = {}
                for word in product((-1,1),repeat=n):
                    u = law.numerator(a,b,word)
                    self.assertNotEqual(u%b,0)
                    self.assertEqual(law.decode(a,b,n,u),list(word))
                    values[u] = word
                self.assertEqual(len(values),2**n)
            with self.assertRaises(ValueError):
                law.decode(a,b,4,0)

    def test_nearest_by_exhaustion(self):
        for a,b in set(law.LAW):
            n = 14
            ans = law.nearest(a,b,n)[-1]
            vals = [0]
            for j in range(n):
                vals = [a*t+b**j*e for t in vals for e in (-1,1)]
            self.assertEqual(ans['minimum'],min(map(abs,vals)))
            self.assertEqual(ans['denominator'],100*b**(n-1))

    def test_ces_identity_and_lower_bound(self):
        r = ec.certify()
        self.assertGreater(r['lower'],1.676)
        self.assertLess(r['upper'],1.664)
        # Build directly from the production, expenditure share and labour equations.
        for C,d,omega,x in product((.043,.07),(.025,.1,.3),(.338,.362),(.1,.4,.55)):
            theta = x/(1+x)
            w = 1.5*(1-omega)**2*(1+x)**2
            pb = (omega/theta)**2
            nd = (.6*pb*1.8*d**.15*C**.1/w)**2.5
            yb = 1.8*nd**.6*d**.15*C**.1
            price = .15*pb*yb/d
            Y = pb*yb/theta
            self.assertAlmostEqual(.6*pb*yb,w*nd,places=9)
            self.assertAlmostEqual((1-omega)*(w/1.5)**(-.5)+omega*pb**(-.5),1.)
            w0 = 1.5*(1-omega)**2
            expr = (.15**1.6*1.8**4*omega**8*(.6/w0)**2.4*C**.4
                    *x**(-8)*(1+x)**3.2*price**(-.6))
            self.assertAlmostEqual(expr/(price*d),1.)
            if Y/w>.955+.2*theta:
                self.assertGreater((price*d)**30*price**3/(C*C),r['L'])
        self.assertEqual(ec.static_bounds(.087,.556),(None,None))
        with self.assertRaises(ValueError):
            ec.static_bounds(.069,.58)

    def test_discount_inequality(self):
        p0 = Parameters()
        F = .556378574956403
        C = .08728287476468252
        d = 1.5*C
        # At the stationary allocation with a constant C the adjustment terms vanish.
        self.assertAlmostEqual((2/3)*F*d/C-F,0.)
        self.assertEqual(ec.weight_ceiling(C,F,2*F,d,C),.5)
        cap = ec.weight_ceiling(C,F,F,4*d,C,.99)
        self.assertGreater(cap,.25)
        self.assertLess(cap,.27)
        self.assertAlmostEqual(ec.predecessor_capacity(.97,.97,p0),1.45)

    def test_coordinate_margins_are_not_a_pair(self):
        v, _ = p.geometry(np.array([[1.,.9],[1.1,1.]]),np.array([1.,1.]))
        self.assertEqual(v['rect'],0.)
        self.assertAlmostEqual(v['distance'],.1)

    def test_archived_necessary_screen(self):
        rec = p.read(p.OUT)
        z = p.validate(rec)
        self.assertEqual([r['index'] for r in z['grid'] if r['kkt_excluded']],list(range(7,16)))
        self.assertFalse(any(r['capacity_violation'] for r in z['grid']))
        self.assertGreater(min(r['geometry']['all']['distance'] for r in z['grid'][1:]),.1)
        self.assertEqual(z['grid'][0]['geometry']['paths']['distance'],0.)
        for k,value in [('D',-.5),('K',1.),('F',.54)]:
            fake = deepcopy(rec)
            fake['summary']['anchor'][k] = value
            with self.assertRaises(ValueError):
                p.validate(fake)
