"""Match #575 groups by the original worker boundary only."""
import unittest
from scripts.lc_evidence import delivery_worker_fifth as f


class Receding(unittest.TestCase):
    def test_calendar(self):
        dates = [f'{2024+i//12}-{i%12+1:02}' for i in range(22)]
        flags = {(d,k):j in (2,8,14) and k<4 for j,d in enumerate(dates) for k in range(8)}
        witnesses = f.select(flags)
        self.assertEqual(len(set(witnesses)),8)
        self.assertEqual(witnesses[:2],[(dates[2],0),(dates[1],0)])
        for a,b in zip(witnesses[::2],witnesses[1::2]):
            self.assertTrue(flags[a])
            self.assertFalse(flags[b])
            self.assertEqual(a[1],b[1])
        flags[dates[2],0] = False
        with self.assertRaises(ValueError):
            f.select(flags)

    def test_outside_checkout(self):
        with self.assertRaises(ValueError):
            f.execute(f.ROOT,0,'run')
