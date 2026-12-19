"""Cross-check E22 signs, state timing, and prior-slack proof without a long tree run."""
from copy import deepcopy
from dataclasses import replace
import unittest

import numpy as np

from model.dsge.local_projection import LocalProjection
from model.dsge.residuals import evaluate
from model.dsge.shocks import kernel, mappings
from model.dsge.state import Branch, effective_capacity, next_state
from scripts.lc_evidence import prior_slack as s


class PriorSlack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = LocalProjection()

    def test_sign_families(self):
        p = self.model.p
        families = s.sign_groups()
        for i,(_,e) in enumerate(kernel(p)):
            old = -e*np.array(p.shock_scales)/p.shock_persistence
            self.assertLess(max(abs(old)),.015)
            for j,(_,v) in enumerate(kernel(p)):
                z = old*p.shock_persistence+v*p.shock_scales
                np.testing.assert_allclose(z,np.array(families[i][j])*.01,atol=1e-15,rtol=0)
        self.assertEqual(sum(g.count((0,0,0,0)) for g in families.values()),16)

    def test_reverse_plant_and_binding_direction(self):
        m = self.model
        for mature in (0.,.16,.63):
            for older in (.10,.35):
                state = replace(m.s0,mature=mature,ramp=np.array([.029,older]))
                nxt = next_state(state,m.c0,np.ones(4),m.p)
                lower = (.8*nxt.mature+.45*nxt.ramp[1])/.97
                self.assertAlmostEqual(effective_capacity(state,m.p)-lower,.20*mature)
                # Unknown old mature is nonnegative; if zero this lower bound is attained.
                self.assertGreater(lower,.05)

    def test_original_e22_financial_sign(self):
        # A deliberately non-equilibrium multiplier isolates the sign of E22.F.
        m = self.model
        p,st = m.p,m.s0
        for short in (-.04,.04):
            h = np.array([.11,-.11-short,short])
            z = replace(m.c0,positions=h,forward=.556,collateral_multiplier=.003)
            branches = []
            for i,(pr,e) in enumerate(kernel(p)):
                cons = z.consumption*(1+np.array([.001*i,-.004*i,.003*i,-.002*i]))
                child = replace(m.c0,consumption=cons,spot=.51+i*.002)
                branches.append(Branch(pr,e,next_state(st,z,e,p),child))
            raw = evaluate(st,z,branches,p)
            self.assertFalse(raw['domain_errors'])
            q0,gaps = s.signed_price([b.choice.as_dict() for b in branches],z.forward)
            means = raw['diagnostics']['sdf_means']
            self.assertAlmostEqual(float(q0),.4*means[0]/z.consumption[0])
            self.assertNotEqual(gaps['I'],gaps['D'])
            for j,k in enumerate(('I','D','F_subgradient'),1):
                bare = float(gaps[s.NAMES[j-1]])*means[j]
                wedge = z.collateral_multiplier*mappings(st,p)['collateral']*z.spot if j==3 else 0.
                self.assertAlmostEqual(raw['residuals']['E22.futures_'+k],
                                       bare-wedge*np.sign(short),places=13)

    def test_discount_and_wedge_stress(self):
        tau = 1.e-8
        for sign in (-1.,1.):
            for magnitude in (0.,1.e-8,2.e-7,.031):
                gaps = {k:magnitude*sign for k in s.NAMES}
                bounds = s.owner_bounds(.287,gaps)
                for q in (.287-4*tau,.32,.99,1.3,2.7):
                    price = 1.142+.456*q
                    slack = q*.19999-.211*.041*price
                    self.assertGreater(slack,.148*q)
                    for lam in (0.,tau/slack,-tau):
                        em = q*(1-lam)-tau
                        for gap in (magnitude*sign+tau,magnitude*sign-tau):
                            raw = em*gap+lam*.211*price
                            self.assertGreaterEqual(abs(raw),float(bounds['F_before_margin']))
                            self.assertGreaterEqual(abs((q-4*tau)*gap),float(bounds['I'])-1e-20)
        with self.assertRaises(ValueError):
            s.owner_bounds(.21,gaps)
        with self.assertRaises(ValueError):
            s.signed_price([], .55)

    def test_complementarity_error_budget(self):
        # Use worst allowed E09 errors; no replacement of the prior price by today's spot.
        tau = 1e-8
        for q in (.21,.42,1.,2.4,120.):
            c = 1.87*(q+4*tau)
            y = c*(c+.5+2*tau)
            w = (tau+np.sqrt(tau**2+4*y))/2
            self.assertLess(w,c+.25+2*tau)
            production = (w/5+.21+.8+.15*.546*(1+q+4*tau)+tau/.007+2*tau+tau)
            self.assertLess(production,1.142+.456*q)
            self.assertLess(production/q,5.90)
            self.assertLess(.211*.041*production,.052*q)

    def test_domain_and_receipt(self):
        h,z,_ = s.setup()
        result = s.validate(s.read(s.OUT))
        self.assertGreater(result['proof']['minimum_K'],.5534)
        self.assertTrue(all(v>0 for v in result['proof']['margins'].values()))
        for key,bad in [('bonds',[-.05,-.10,-.02,.17]),('positions',[.1,-.1,0.]),
                        ('inventory',.1),('late',0.)]:
            v = deepcopy(z)
            v[key] = bad
            with self.assertRaises(ValueError):
                s.certify(h,v)
        result['proof']['minimum_slack'] = .99
        with self.assertRaises(ValueError):
            s.validate(result)
