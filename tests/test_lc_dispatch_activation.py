import unittest
import numpy as np
from scripts.lc_evidence import dispatch_activation as study


class ResponseTest(unittest.TestCase):
    def test_covariance_can_change_without_discount_or_activity_mean_shifts(self):
        old=np.tile([.8,1.2],8)
        new=old[::-1]
        payoff=np.tile([.1,-.1],8)
        def data(m):
            terms=study.accounting.moments(m,payoff)
            row=dict(marginal=.04,raw=.04-m@payoff/16.,**terms)
            return dict(bond=.99-m.mean(),routes={k:row for k in study.ROUTES})
        rows=study.contrast(data(old),data(new))
        for k in study.ROUTES:
            self.assertEqual(study.leader(rows[k]['terms']),'covariance')
            self.assertAlmostEqual(rows[k]['change'],-.04)

    def test_refuse_changed_current_entry(self):
        z=dict(m=1.,y=0.,cov=0.,raw=1.,marginal=1.)
        a=dict(bond=.1,routes={k:z for k in study.ROUTES})
        b=dict(a,routes=dict(a['routes'],salt=dict(z,marginal=2.)))
        with self.assertRaises(ValueError):
            study.contrast(a,b)
        self.assertEqual(study.leader({'discount':.01,'payoff':-.01}),'tie')
