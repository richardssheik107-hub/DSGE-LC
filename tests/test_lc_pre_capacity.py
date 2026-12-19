"""Check analytic signs, exact power clearing and conditional timing in 37c."""
from copy import deepcopy
import unittest

import numpy as np

from model.dsge.parameters import Parameters
from model.dsge.state import effective_capacity
from model.dsge.local_projection import LocalProjection
from scripts.lc_evidence import pre_capacity as c


class PreCapacity(unittest.TestCase):
    def test_eighth_power_identity(self):
        for om in (.338,.35,.362):
            for X in (.45,.51,.535,.62):
                d,a = .23,.41
                w0 = 1.5*(1-om)**2
                w = w0*(1+X)**2
                theta = X/(1+X)
                pb = (om/theta)**2
                n = (.6*pb*1.8*d**.15*a**.1/w)**2.5
                y = 1.8*n**.6*d**.15*a**.1
                price = .15*pb*y/d
                check = c.price8(*map(c.r,(om,w0,a,d,X)))
                self.assertAlmostEqual(float(check)/price**8,1.,places=12)

    def test_crossing_payoff(self):
        for U,C,Q,p,v in c.PLAN['certificate']:
            d = np.linspace(0,U-C,301)
            # Most permissive next commitment, even with no physical decay.
            ceiling = 2*U-C-d
            benefit = ((2/3)*d/C-1)*p+.15*(ceiling-C)
            self.assertLess(benefit.max(),0.)
            self.assertAlmostEqual(benefit.max(),max(benefit[0],benefit[-1]))

    def test_wage_split(self):
        for U,C,Q,p,v in c.PLAN['certificate']:
            w = np.linspace(.61,.658*1.51**2,501)
            coef = .15*.51/(1+.60*.51)/(Q-C)
            upper = coef*(.25+np.sqrt(.25**2+w**2)-w*Q/5)
            a = .15*(.69-Q)/(.99*.555)
            lower = (w/5+.19+.8*(Q/.69)**2+.15*(Q-.71)-.02*a)/(1+a)
            self.assertLess(max(upper-lower),0.)
            self.assertAlmostEqual(max(upper-lower),max((upper-lower)[[0,-1]]))

    def test_invalid_hypotheses_reject(self):
        for row in [[.86,.40,.545,.174,.98],[.86,.44,.50,.174,.98],[.86,.44,.545,.70,.98]]:
            with self.assertRaises(ValueError):
                c.certify(row)

    def test_plant_backward_transition(self):
        model = LocalProjection()
        p = Parameters()
        state = model.s0
        dep = 1-p.depreciation
        self.assertLess(effective_capacity(state,p),state.mature/dep**2)
        # Three-month gestation: an extra start today cannot increase capacity
        # next month or the month after. It reaches ramp one at the third transition.
        from dataclasses import replace
        from model.dsge.state import next_state
        control = replace(model.c0,investment=model.c0.investment+.1)
        a,b = state,state
        for k in range(3):
            a = next_state(a,model.c0,np.ones(4),p)
            b = next_state(b,control if k==0 else model.c0,-np.ones(4),p)
            self.assertAlmostEqual(effective_capacity(b,p)-effective_capacity(a,p),.045 if k==2 else 0.)

    def test_logged_sample_and_certificates(self):
        rec = c.read(c.OUT)
        z = c.validate(rec)
        self.assertEqual(z['paths']['n'],3312)
        self.assertTrue(all(x==0 for x in z['paths']['above']))
        v = next(t for t in z['conditions'] if t['U']==.86)
        self.assertEqual(v['excluded_ids'],[5,6])
        self.assertEqual(v['lag'],9)
        self.assertEqual(v['earliest_date'],13)
        self.assertTrue(z['mature']/.97**8<.86<z['mature']/.97**9)
        broken = deepcopy(rec)
        broken['summary']['conditions'][0]['margins']['root_sign_min'] = 0.
        with self.assertRaises(ValueError):
            c.validate(broken)
