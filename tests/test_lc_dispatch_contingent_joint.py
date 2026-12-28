import unittest
import numpy as np
from scripts.lc_evidence import dispatch_contingent_market as m


class ContingentJoint(unittest.TestCase):
    def test_roster(self):
        panel=dict(attempts=176,numerical_errors=0,internal=176,passed=176,targets=1856,
                   terminal_checks=176*16384,edges=32*585*176,max_steps=7,worst_check=1.e-11,
                   worst_residual=1.e-11,strict_min=1.e-8,choice=None,failed_checks=[])
        m.prior.validate(panel)
        for bad in (dict(targets=1800),dict(attempts=175),dict(strict_min=0.),dict(edges=0),
                    dict(passed=175),dict(worst_check=2.e-8)):
            with self.assertRaises(ValueError):
                m.prior.validate(panel|bad)

    def test_signed_plan_and_flows(self):
        one=np.ones(8)
        sign=m.rows.SIGNS[1::2,0]
        a={k:one.copy() for k in m.rows.FIELDS}
        a.update(q=3*one,physical=1.99*one,batch=2*one,menu=0*one)
        z=dict(a,menu=.2*one,selected=one+.2*sign,q=3*one+.09*sign,
               sc=one+.09*sign,unassigned=one+.09*sign,flex=one+.09*sign,gate=2*one+.09*sign)
        a['gate']=2*one
        result=m.paired([z],[a],0)
        for r in result.values():
            m.identities(r)
        self.assertAlmostEqual(result['change']['menu'],.2)
        self.assertAlmostEqual(result['increment']['selected'],.4)
        self.assertAlmostEqual(result['increment']['q'],.18)
        with self.assertRaises((ValueError,AssertionError)):
            m.paired([z],[a],1)
