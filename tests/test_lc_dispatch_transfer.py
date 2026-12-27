import unittest
from fractions import Fraction as F
from scripts.lc_evidence import dispatch_transfer as t


class TransferTest(unittest.TestCase):
    def test_calendar(self):
        self.assertEqual(t.calendar(['2024-12','2025-01','2025-03']),[[0,1],[2]])
        with self.assertRaises(ValueError):
            t.calendar(['2025-01','2025-01'])

    def test_shared_delayed_stock(self):
        # Paid stock changes of +1 are individually attainable, but not twice.
        spec=t.bands([(1,1,1,1,0),(1,1,1,1,0)],False)
        self.assertFalse(t.feasible(spec,0,0))
        self.assertTrue(t.feasible(spec,0,1))
        self.assertEqual(t.lower_bound(spec),F(1,2))

    def test_survival_plus_loss_once(self):
        # Hold one extra, then take it back out. The loss and receipt sum to one.
        spec=t.bands([(2,1,1,1,0),(1,F(-1,2),0,1,0)],False)
        self.assertTrue(t.feasible(spec,0,0))
        self.assertEqual(t.lower_bound(spec),0)

    def test_shortening_and_more_flexible_outflow(self):
        rows=[(1,-2,1,2,0),(1,0,0,1,0)]
        spec=t.bands(rows,False)
        self.assertFalse(t.feasible(spec,0,1))
        self.assertTrue(t.feasible(spec,-1,1))
        self.assertEqual(t.lower_bound(spec),F(2,3))
        self.assertEqual(t.lower_bound(t.bands(rows,True)),0)
