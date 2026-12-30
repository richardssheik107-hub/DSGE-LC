"""Portable #957 calendar, terminal, information and receipt checks."""
from datetime import date
from unittest import TestCase
import numpy as np

from scripts.lc_evidence import dispatch_bridge_clock as s


class BridgeClock(TestCase):
    def test_natural_suffix(self):
        old=['2024-07','2024-08','2024-09']
        np.testing.assert_array_equal(s.align(old,old[1:]),np.tile(np.arange(64),8))
        with self.assertRaises(ValueError):
            s.align(old,old[:2])
        with self.assertRaises(ValueError):
            s.layout('2025-03','2025-05')

    def test_special_windows(self):
        a,b = (s.windows()[m] for m in ('2026-02','2026-03'))
        self.assertEqual(a['old'],a['reset'])
        self.assertEqual((b['n'],b['unique']),(4096,64))
        self.assertEqual(b['old_tail'],[0,None])
        self.assertEqual(b['reset_tail'],[2,1])
        with self.assertRaises(ValueError):
            s.coverage(4)

    def test_counts(self):
        self.assertEqual(s.support(s.windows()),{
            '1':dict(windows=20,addresses=13824,reset=1728,terminal=[1,0]),
            '2':dict(windows=19,addresses=9728,reset=1664,terminal=[19,1])})

    def test_safe_release(self):
        today=date(2025,1,2)
        yesterday=date(2025,1,1)
        f=s.common.opening.status
        self.assertEqual(f([None,today],today),'late')
        self.assertEqual(f([None,yesterday],today),'unknown')
        self.assertEqual(f([yesterday],today),'early')

    def test_receipt(self):
        z=s.read(s.PUBLIC)
        s.verify(z)
        self.assertEqual(z['overlap']['support']['2']['addresses'],2048)
        self.assertEqual(z['clock']['entry_all'][2],[0,16,4])
        z['clock']['exit_all'][2]=[6,6,8]
        with self.assertRaises(ValueError):
            s.verify(z)
