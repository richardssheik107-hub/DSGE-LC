import unittest
from copy import deepcopy

import numpy as np

from scripts.lc_evidence import rolling_shipments as rs
from scripts.lc_evidence.record import read


class DeliveryTests(unittest.TestCase):
    def test_calendar_neither_double_counts_nor_loses_old_goods(self):
        start,stock,paid = rs.mapping(5,3,.9)
        self.assertEqual(start.shape,(5,15))
        # Made in period 1, shipped three months later.
        np.testing.assert_allclose(start[:,5],[0,1,0,0,0])
        np.testing.assert_allclose(stock[:,5],[0,1,.9,.81,0])
        np.testing.assert_allclose(paid[:,5],[0,0,0,0,.729])
        self.assertEqual(paid[:,-1].sum(),0.)

    def test_same_turnover_gives_exact_share(self):
        q = np.ones(5)
        s = np.full(5,.4)
        for h in (1,2,3):
            z,y = rs.solve(q,s,h,1.,1.,'delivery',0.)
            low,_ = rs.lower(q,s,h,1.,0.)
            self.assertEqual(z['status'],'optimal')
            self.assertAlmostEqual(low,.4/h)
            self.assertAlmostEqual(z['value'],low)
            self.assertLess(abs(y[1]).max(),1.e-9)
            self.assertAlmostEqual(y[2][1:].max(),low)

    def test_impossible_single_month_carries_certificate(self):
        z,y = rs.solve(np.array([1.,.4,1.]),np.array([.8,.8,.4]),1,1.,1.,'free',1.)
        self.assertIsNone(y)
        self.assertEqual(z['status'],'infeasible')
        self.assertLess(z['proof'],0.)

    def test_audit_rejects_overcommitment(self):
        with self.assertRaisesRegex(ValueError,'Flow'):
            rs.audit(np.ones(3),np.full(3,.5),1,.99,1.,np.full((3,1),.8))

    def test_release_ceilings_and_certificates(self):
        d = rs.validate(read(rs.OUT))
        counts = [x['status'] for blocks in d['data'].values() for b in blocks
                  for x in b['delivery']+b['free']]
        self.assertEqual(len(counts),448)
        self.assertEqual(counts.count('infeasible'),116)
        bad = deepcopy(d)
        bad['data']['weekly_last'][1]['delivery'][1]['value'] = 0.
        with self.assertRaises(ValueError):
            rs.validate(bad)
