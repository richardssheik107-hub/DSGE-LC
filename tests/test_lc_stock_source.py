import unittest
from scripts.lc_evidence import stock_source as s


class TestStockSource(unittest.TestCase):
    def test_inventory_bound(self):
        row=s.accounting(2253.,11566.,13582.,237.)
        self.assertAlmostEqual(row['net_t'],0.)
        self.assertAlmostEqual(row['loss_upper'],2./2253.5)
        self.assertAlmostEqual(row['omitted_inflow_floor_t'],20.535)
        self.assertTrue(row['robust_incompatible'])
        self.assertFalse(s.accounting(300.,50.,51.,290.)['robust_incompatible'])
        self.assertIsNone(s.accounting(300.,50.,51.,310.)['loss_upper'])

    def test_extreme_corners(self):
        from itertools import product
        for v in [(2253.,11566.,13582.,237.),(300.,50.,51.,290.)]:
            possible=[]
            for a,b,c,d in product(*[[n-.5,n+.5] for n in v]):
                possible.append((a+b-c-d)/a)
            self.assertAlmostEqual(s.accounting(*v)['loss_upper'],max(possible))

    def test_assessment(self):
        self.assertEqual(s.charge('receipt_like',30),150.)
        self.assertEqual(s.charge('new_exempt',30),175.)
        self.assertEqual(s.charge('new_10t',30),1095.)
        self.assertEqual(s.charge('new_20t',30),995.)
        gap,r=s.sensitivity(100000.,101000.,30,'new_20t',0.)
        self.assertEqual(gap,-5.)
        self.assertAlmostEqual(s.sensitivity(100000.,101000.,30,'new_20t',r)[0],0.,places=8)
        with self.assertRaises(ValueError):
            s.charge('unknown',30)

    def test_archive(self):
        v=s.validate(s.read(s.OUT))
        firms=[r for r in v['firms'] if r['firm']=='zang']
        self.assertEqual(len(firms),5)
        self.assertTrue(all(r['robust_incompatible'] for r in firms))
        self.assertTrue(all(abs(r['net_t'])<1.e-7 for r in firms))
        self.assertEqual(firms[0]['listed_other'],162.)
        for row in v['selected']:
            self.assertLessEqual(row['receipt_like'],row['new_exempt'])
            self.assertLessEqual(row['new_exempt'],row['new_20t'])
            self.assertLessEqual(row['new_20t'],row['new_10t'])
