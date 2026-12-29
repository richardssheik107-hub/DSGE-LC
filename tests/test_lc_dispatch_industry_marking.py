from unittest import TestCase
import numpy as np
from scripts.lc_evidence import dispatch_industry_marking as marking


class Aggregates(TestCase):
    def test_month_weights(self):
        z = {d:dict(a=np.ones(n),u=np.full((n,8),y),risk=np.full(n,2*y),jensen=np.full(n,-y))
             for d,n,y in [('a',8,1.),('b',64,-1.)]}
        result = marking.components(z,['a','b'])
        self.assertEqual(result['mean_revaluation'],0.)
        self.assertEqual(result['rms_revaluation'],1.)
        self.assertEqual(result['cross'],-4.)

    def test_gate(self):
        z = dict(expected=22,n=22,coverage=dict(omitted=0),
                 differences=dict(point_mae=-.1,crps_mean=-.01),
                 gates={k:dict(deletion_failures=0,deletion_range=[-.3,-.001],passed=True)
                        for k in ('point_mae','crps_mean')})
        self.assertEqual(marking.check(z,22),(True,True))
        z['gates']['point_mae']['deletion_range'][1] = 0.
        with self.assertRaises(ValueError):
            marking.check(z,22)
