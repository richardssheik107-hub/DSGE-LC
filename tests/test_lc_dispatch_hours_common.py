import unittest
import numpy as np

from scripts.lc_evidence import dispatch_hours_common as c


class SameRoot(unittest.TestCase):
    def test_inherited_demand_is_one_change(self):
        x = np.zeros(27)
        x[[0,23]] = .02
        c.compare_roots(x,np.zeros(27),.02)
        for k in (1,17,18,23,25):
            wrong = x.copy()
            wrong[k] += .01
            with self.assertRaises(ValueError):
                c.compare_roots(wrong,np.zeros(27),.02)

    def test_disjoint_prices_cannot_be_pooled(self):
        first = np.zeros((64,len(c.NAMES)),bool)
        second = np.zeros((512,len(c.NAMES)),bool)
        first[1,8] = True
        second[[7,16],8] = True
        self.assertEqual(c.hits(first,second)['joint']['six'],0)
        second[[8,15],8] = True
        r = c.hits(first,second)
        self.assertEqual((r['prefixes'],r['joint']['six']),(1,2))

    def test_directional_and_distance_checks(self):
        y = np.full(7,.003)
        x = np.tile(y,(64,1))
        x[0] *= -1
        z = dict(zip(c.NAMES,c.mask(x,y,(.002,.004))[0],strict=True))
        self.assertTrue(z['both'] and z['plan_qs_band'])
        self.assertFalse(z['four'] or z['plan_qs'] or z['printed'] or z['six'])

    def test_price_band_closed_and_stock_dead_zone(self):
        y = np.zeros(7)
        x = np.zeros((64,7))
        x[0,4] = .01
        x[1,4] = np.nextafter(.01,1.)
        x[2,2] = c.EPS
        x[3,2] = np.nextafter(c.EPS,1.)
        flags = c.mask(x,y,(-.001,.001))
        self.assertEqual(flags[:4,8].tolist(),[True,False,True,False])

    def test_reject_plan_within_siblings(self):
        a = np.zeros((64,len(c.NAMES)),bool)
        b = np.zeros((512,len(c.NAMES)),bool)
        a[0,12] = True
        z = c.hits(a,b)
        z['mar_mean'] = dict(direction=[False]*4,within=[False]*7)
        with self.assertRaises(ValueError):
            c.verify_counts(z)


if __name__ == '__main__':
    unittest.main()
