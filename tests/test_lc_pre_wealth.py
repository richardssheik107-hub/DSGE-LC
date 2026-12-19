"""Independent algebra, domain and tamper checks for 38b."""
from copy import deepcopy
from fractions import Fraction
import unittest
from unittest.mock import patch

import numpy as np

from scripts.lc_evidence import pre_wealth as m


class PreWealth(unittest.TestCase):
    def test_worker_euler_including_debt_floor(self):
        for c in (.7,1.2,1.45):
            for due in (-.49,0.,.5):
                for new,eta in ((-.5,.4),(-.5,0.),(-.05,0.),(.31,0.)):
                    future = np.linspace(.85,1.75,16)
                    q = .99*c*np.mean(1/future)+eta
                    n2 = (c+q*new-due)/c
                    if n2<=0:
                        continue
                    lower = n2+due/c-1
                    forward = .99*np.mean(new/future)
                    self.assertAlmostEqual(forward-lower,-eta*new/c)
                    self.assertLessEqual(lower,forward+1e-14)
        # Jensen growth, starting at the conservative upper cutoff.
        y = Fraction(163,100)
        for _ in range(10):
            z = (Fraction(61,100)**2*y*y+y-1)/Fraction(99,100)
            self.assertGreater(z,y)
            y = z
        self.assertGreater(y,10)

    def test_product_from_production(self):
        # Directly compute labor demand and output from E03, without using T(P).
        for om in (.3453,.35,.3547):
            for x in (.17,.40,.46,.55,.58):
                for d in (.02,.13,.3):
                    C = .0872829
                    w = 1.5*(1-om)**2*(1+x)**2
                    theta = x/(1+x)
                    pb = (om/theta)**2
                    nd = (.6*pb*1.8*d**.15*C**.1/w)**2.5
                    yb = 1.8*nd**.6*d**.15*C**.1
                    v = pb*yb/(theta*w)
                    P = .15*pb*yb/d
                    T = P*d
                    direct = float(m.price_product(*map(m.r,(om,C,x))))
                    self.assertAlmostEqual(direct/(T**5*P**3),1.,places=12)
                    term = 1.5*(1-om)**2
                    rhs = (.15**34*1.8**20*.6**12*om**40*term**14*C**2
                           *(1+x)**42*v**26/x**14)
                    self.assertAlmostEqual(rhs/(T**31*P**3),1.,places=11)

    def test_concave_envelope_and_derivative(self):
        for extra in (None,m.r(.223)):
            for x in (.2,.5,.59):
                bound = m.labor_test(m.r(1.06),m.r(x),m.r(.60),extra)
                for q in map(m.r,(.05,.266,.545,.616)):
                    y,dy = bound(q)
                    for p in map(m.r,(0.,.21,.4,.545,.58,.686)):
                        self.assertLessEqual(bound(p)[0],y+dy*(p-q))
                    h = Fraction(1,10**7)
                    approx = (bound(q+h)[0]-bound(q-h)[0])/(2*h)
                    self.assertLess(abs(float(approx-dy)),1e-7)

    def test_other_owners_budget_signs(self):
        # Price and old quote differ; a reversed old futures payoff fails.
        for P in (.35,.54,.83):
            F,C,d,w,N = .55638,.087283,.142,1.36,1.03
            bI,bW,bD,bF = -.10,-.05,-.05,.20
            hI,hD = .13568,-.09473
            hF = -hI-hD
            cw,cd,cf = w/N,.028,.002
            plan_cost = .075*(.022-C)**2
            rev = P*d/.15
            worker = w*N+bW-cw
            buyer = rev-.6*rev-P*(d+C)+bD+hD*(P-F)-cd-plan_cost
            trader = bF+hF*(P-F)-cf
            ceiling = w*(N-1/N)-bI-hI*(P-F)+5*P*d/3-P*C
            self.assertAlmostEqual(ceiling-(worker+buyer+trader),cd+cf+plan_cost)

    def test_weighted_procurement(self):
        # Use unequal SDF weights rather than taking them to be 1/16.
        M = np.linspace(.5,1.42,16)
        P = np.linspace(.41,.67,16)
        F = M@P/M.sum()
        d = np.linspace(.12,.16,16)
        plan = np.linspace(.082,.091,16)
        C = .087283
        raw = np.mean(M*((2/3)*P*d/C-P+.15*(plan-C)))
        avg = M@(P*d+.225*C*plan)/M.sum()
        self.assertAlmostEqual(raw,M.mean()*(avg/(1.5*C)-F-.15*C))

    def test_affine_tail_separation(self):
        # Outside the small-plan windows no further branch assumption is needed.
        for lo,hi,plan in ((.001,.35,0.),(.35,.70,.032),(.70,.84,.025),(.84,8.,0.)):
            p = np.linspace(lo,hi,601)
            t = .07025*(p/.55638)**(-3/31)
            target = .07086-.07025*3/31*(p/.55638-1)
            self.assertGreater(min(t+.225*.087282*plan-target),0.)
        with patch.object(m,'A',m.r(.071)):
            with self.assertRaises(ValueError):
                m.product_bound(m.Proof())

    def test_coordinates_and_receipt(self):
        rec = m.read(m.OUT)
        z = m.validate(rec)
        self.assertEqual(z['excluded'],[5,6])
        self.assertLess(z['proof']['previous']['prior_upper'],.446152)
        self.assertGreater(z['proof']['previous']['finite_discount_min'],1.90950)
        self.assertTrue(all(v>0 for v in z['proof']['margins'].values()))
        anchor = m.read(m.pc.prev.OUT)['summary']['anchor']
        src = m.read(m.pc.OUT)['summary']
        for key,value in [('inventory',.001),('Knext',.72),('bonds',[0.]*4),
                          ('positions',[0.]*3),('z',[.01]*4)]:
            changed = deepcopy(z['coordinates'])
            changed[key] = value
            with self.assertRaises(ValueError):
                m.check_coordinates(changed,anchor,src)
        rec['summary']['proof']['previous']['prior_upper'] = .3
        with self.assertRaises(ValueError):
            m.validate(rec)
