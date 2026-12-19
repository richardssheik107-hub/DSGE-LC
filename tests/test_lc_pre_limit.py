"""Independent tests for the tighter predecessor certificate, including timing and signs."""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import unittest

import numpy as np

from model.dsge.local_projection import LocalProjection
from model.dsge.state import next_state
from scripts.lc_evidence import pre_limit as h


class PreLimit(unittest.TestCase):
    def test_nonstationary_construction(self):
        # Unequal inherited projects catch a reversal/duplication of the queue.
        model = LocalProjection()
        state = replace(model.s0,construction=np.array([.016,.037]))
        action = replace(model.c0,investment=.024)
        nxt = next_state(state,action,np.ones(4),model.p)
        new,total = h.inherited(*nxt.construction,nxt.ramp[0])
        self.assertEqual(new,action.investment)
        self.assertEqual(total,sum(state.construction))
        with self.assertRaises(ValueError):
            h.inherited(.02,.03,-.001)

    def test_prior_omega_words(self):
        for now in (-.0001,0.,.0001):
            for sign in (-1,1):
                old = (now-.01*sign)/.80
                w = .35*np.exp(old)/(.65+.35*np.exp(old))
                bands = [a<=w<=b for a,b in h.B['omega']]
                self.assertEqual(bands,[True,False] if sign==1 else [False,True])
                for sibling in (-1,1):
                    level = .80*old+.01*sibling
                    self.assertLessEqual(abs(level),.0201+1e-16)

    def test_mixed_floor_in_resource_bound(self):
        # A downward revision of Q changes both level and slope, with a smooth kink.
        for u in (h.r(.32),h.Q,h.r(.49),h.r(.52),h.r(.66)):
            for lag in (.4909,.50187653,.545518,.654622):
                q = float(u)
                true = .195*q+.80/3*q**3/.686**2+.075*(q-lag)**2
                self.assertGreaterEqual(true+1e-14,float(h.cost(u)))
            gap = Fraction(1,10**8)
            numerical = (h.cost(u+gap)-h.cost(u-gap))/(2*gap)
            self.assertLess(abs(float(numerical-h.cost_slope(u))),1e-8)
        self.assertEqual(h.cost(h.r(.6)),h.r(.195)*h.r(.6)+h.r(.8)*h.r(.6)**3/(3*h.K**2))

    def test_tangent_over_every_price_cell(self):
        count = 0
        for i in range(56,164):
            lo,hi = Fraction(i,200),Fraction(i+1,200)
            cap = float(h.plan_bound(lo,hi))
            p = np.linspace(float(lo),float(hi),71)
            lower = .07023*(p/.55638)**(-3/31)
            lhs = .07109-.0138*(p-.55638)-lower
            self.assertGreaterEqual(cap+3e-14,np.max(lhs)/(.225*.087282))
            if cap>0:
                count += 1
                self.assertLess(cap,.0475)
                quote = (float(hi)+.049)/(.99*.70)
                self.assertGreater((1.01e-34*cap**2/quote**3)**(1/30),1.5*cap*(quote+.15*cap))
        self.assertEqual(count,100)

    def test_closed_rectangles(self):
        t = h.m.Proof()
        rows,bands = h.previous(t)
        self.assertEqual(len(rows),132)
        for a in (0,66):
            part = rows[a:a+66]
            self.assertEqual(part[0]['q_left'],1.60)
            self.assertEqual(part[-1]['q_right'],1.93)
            self.assertEqual([v['q_left'] for v in part[1:]],[v['q_right'] for v in part[:-1]])
        for b in bands:
            self.assertEqual(sum(b['exclusion'].values()),66)
        for v in rows:
            # Independent check of the resource requirement in wage/consumption units.
            x = v['x_max']
            g = 1-.4*x/(1+x)
            lo,hi = 1.5*(1-v['omega_right'])**2,v['wage_max']
            w = np.linspace(lo,hi,11)
            k = .197*.4909+.80/3*.4909**3/.69**2+.075*(.37-.087285)**2
            k += .36*.021+.1*.021**2+.05*.021*.042
            b = w*.4909/5+g*k
            allowed = (np.sqrt(b**2+4*g*w**2)-b)/(2*g)
            wage_limit = hi/v['labor_min']
            required = .7298*v['q_left']/.99
            self.assertGreater(required,min(allowed.max(),wage_limit))
            self.assertEqual(required>wage_limit,v['labor_gap']>0)
            self.assertEqual(required>allowed.max(),v['resource_gap']>0)

    def test_without_construction_cost_lower_bound(self):
        # Only weaken the proof inequality. The model, costs and transitions remain unchanged.
        r = h.r
        q0,price,safe = map(r,(.4909,.555,.7298))
        k = r(.197)*q0+r(.80)/3*q0**3/r(.69)**2+r(.075)*(r(.37)-r(.087285))**2
        self.assertEqual(h.lag_cost()-k,r(.0076482))
        def resources(x,w_upper,c,w_lower):
            f = 1-r(.4)*x/(1+x)
            return min(f*c*c+c*(q0*w/5+f*k)-w*w for w in (w_lower,w_upper))
        for w in (h.w0(r(.353)),h.w0(r(.347))*r(1.515)**2):
            self.assertGreater(resources(r(.515),w,r(1.93)*safe/r(.99),w),0)
        counts = []
        for left,right in h.B['omega']:
            low,high = map(r,(left,right))
            tally = [0,0,0]
            for j in range(320,386):
                q = Fraction(j,200)
                c = safe*q/r(.99)
                g = r(.087285)+h.M*(q+r(.005))
                d = q0-g
                P = r(.99)*price*q-r(.02)
                a,b = r(.1),r(.515)
                for _ in range(15):
                    x = (a+b)/2
                    if h.power(high,g,x)>=P**8*d**5:
                        a = x
                    else:
                        b = x
                self.assertLess(h.power(high,g,b),P**8*d**5)
                w = h.w0(low)*(1+b)**2
                labor = (q0/5+h.f(b)*P*d/(r(.15)*h.w0(low)*b*(1+b)))*c>w
                budget = resources(b,w,c,h.w0(high))>0
                self.assertTrue(labor or budget)
                tally[2 if labor and budget else 0 if labor else 1] += 1
            counts.append(tally)
        self.assertEqual(counts,[[48,13,5],[47,15,4]])

    def test_receipt_and_domains(self):
        rec = h.read(h.OUT)
        z = h.validate(rec)
        self.assertEqual([x['index'] for x in z['coverage']['excluded']],[3,4,5,6])
        self.assertTrue(all(x['lagged']>.4909 for x in z['coverage']['excluded']))
        self.assertGreater(z['proof']['finite_bond_min'],1.60024)
        self.assertTrue(all(g>0 for g in z['proof']['margins'].values()))
        changed = deepcopy(rec)
        changed['summary']['plant']['second'] = .01
        with self.assertRaises(ValueError):
            h.validate(changed)
