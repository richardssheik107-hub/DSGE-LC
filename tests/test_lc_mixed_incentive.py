import unittest

import numpy as np

from scripts.lc_evidence import mixed_incentive as mi


class Incentives(unittest.TestCase):
    def test_price_sign_and_lags(self):
        # Mica cost minus spodumene cost is +5, -3, +2 in report order.
        x = np.array([[0.,0.,0.,5.,-3.,2.]])
        r = mi.pricing(np.vstack([x,x]),np.array([1,-1]))
        self.assertEqual(r['now'],1)
        self.assertEqual(r['previous'],1)
        self.assertEqual(r['even_flexible'],0)
        self.assertAlmostEqual(r['common_gap'],0.)
        q = mi.pricing(np.array([[0.,0.,0.,7.,8.,6.]]),np.array([1]))
        self.assertAlmostEqual(q['common_gap'],6.)

    def test_equal_exposure(self):
        m = mi.ml.mr.Margins(mi.ml.mr.design('214_all'))
        poly = mi.ml.matrix(m,m.shares,'III')
        self.assertIs(mi.incentives(m,poly,True),poly)
        alt = mi.incentives(m,poly,False)
        # With equal exposures the less curved route has the greater rent.
        x = np.r_[1.,0.,.002,.002]
        self.assertTrue(np.allclose(alt[0][-2:]@x,0.))
        x[-1] += .01
        self.assertGreater(max(alt[0][-2:]@x),0.)

    def test_unequal_exposure(self):
        for name in ['214_reverse','214_buffer']:
            m = mi.ml.mr.Margins(mi.ml.mr.design(name))
            poly = mi.ml.matrix(m,m.shares,'III')
            alt = mi.incentives(m,poly,False)
            reject,ok = 0,0
            for h in np.linspace(-.15,.045,60):
                for y in np.linspace(-.007,.008,9):
                    gain = h-m.expo*y
                    rates = m.r0+gain/m.slopes
                    if rates.max()>m.usable:
                        continue
                    profit = gain*rates-.5*m.slopes*(rates-m.r0)**2
                    x = np.r_[1.,0.,y,h]
                    ruled_out = max(alt[0][len(poly[0]):]@x)>1.e-10
                    if profit[0]>=profit[1]:
                        ok += 1
                        self.assertFalse(ruled_out)
                    if ruled_out:
                        reject += 1
            self.assertGreater(min(reject,ok),0)

    def test_public(self):
        v = mi.validate(mi.read(mi.OUT))
        self.assertEqual(len(v['cases']),6)
