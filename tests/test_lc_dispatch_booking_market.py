import unittest
import numpy as np
from scripts.lc_evidence import dispatch_booking_market as m, dispatch_appointment_market as control
from tests.test_lc_dispatch_defer_problem import factory, original_four


class Matched(unittest.TestCase):
    def test_fixed_appointment_is_an_equation(self):
        t=factory()
        with m.s.model.installed(t,'both'):
            x,v=original_four(t)
            for j in (1,2):
                b=m.s.fixed.Fixed(t,x,v,j)
                X,V=b.init(4,b.seed)
                p=b.allocation(X[j-1],V[j-1])
                a=b.allocation(X[j],V[j])
                np.testing.assert_allclose(a['booked'],b.m.c0.flexible)
                for scaled in (False,True):
                    row=b.equations(X[j-1],p,a,scaled)
                    np.testing.assert_allclose(row[:,32],0.,atol=1.e-12)
                    altered=dict(p,booking=p['booking']+.1)
                    changed=b.equations(X[j-1],altered,a,scaled)
                    np.testing.assert_allclose(changed[:,32],.1*b.m.u/(b.m.pref if scaled else 1.))
                    np.testing.assert_array_equal(row[:,:32],changed[:,:32])

    def test_same_parent_books_and_flex(self):
        den=np.repeat(np.arange(1.,9.),8)
        dy=np.tile([1.,-1.]*4,8)
        z={k:den.copy() for k in (*m.LEVELS,*m.market.rows.MARKET)}
        z.update(prev_q=den,flex=den*(2.+.1*dy),gate=den*(3.+.1*dy),
                 q=den*4.,physical=den*(1.99-.1*dy))
        d=m.moments(z,z)
        self.assertAlmostEqual(d['spread']['flex'],.1)
        self.assertAlmostEqual(d['spread']['change'],.1)
        self.assertAlmostEqual(d['means']['change'],.99)
        z['gate'][1]+=.01
        with self.assertRaises(AssertionError):
            m.moments(z,z)

    def test_tests_require_strict_improvement(self):
        def record(s,m0):
            return dict(diagnostics=dict(candidate=dict(all=dict(spread=dict(flex=s)))),
                        balance=dict(current=dict(build=dict(candidate=dict(mae=m0)))))
        left,right=record(.1,.2),record(.12,.2)
        rule=control.choice.compare
        self.assertEqual(rule(left,'candidate',right,'candidate'),
                         dict(lower_dispersion=True,lower_exit_mae=False))
        self.assertEqual(rule(left,'candidate',left,'candidate'),
                         dict(lower_dispersion=False,lower_exit_mae=False))
