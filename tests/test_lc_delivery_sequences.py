import unittest
import numpy as np
from scripts.lc_evidence import delivery_sequences as s


class Tests(unittest.TestCase):
    def test_allowed_windows(self):
        cohorts = s.cohorts()
        self.assertEqual([len(cohorts[k]) for k in (1,2,3)],[22,20,17])
        self.assertNotIn(['2025-03','2025-05'],cohorts[2])
        self.assertIn(['2026-03','2026-04'],cohorts[2])
        self.assertNotIn(['2026-03','2026-04','2026-05'],cohorts[3])
        self.assertIn(['2026-02','2026-03','2026-04'],cohorts[3])

    def test_no_reselection(self):
        x,y = np.ones((64,4)),np.ones((512,4))
        x[1:,0] = -1.
        y[:8,0] = -1.
        z = s.evaluate([x,y],np.ones((2,4)),[x,y[:64]])
        self.assertTrue(z['spot']['marginal'])
        self.assertTrue(z['spot']['reset'])
        self.assertFalse(z['spot']['full'])
        self.assertEqual(z['qi']['mass'],1.)
        a = s.tally([z])['all']
        self.assertEqual(a['lost_chaining'],1)
        self.assertEqual(a['reset_only'],1)

    def test_equal_path_mass(self):
        x = np.ones((64,4))
        y = np.ones((512,4))
        y[0,1] = -1.
        z = s.evaluate([x,y],np.ones((2,4)))
        self.assertEqual(z['all']['matches'],511)
        self.assertEqual(z['all']['mass'],511/512)
        self.assertIsNone(z['all']['reset'])

    def test_signs_and_missing(self):
        x = np.ones((64,4))
        x[:,3] = s.DEAD
        self.assertFalse(s.evaluate([x],np.ones((1,4)))['all']['full'])
        with self.assertRaises(ValueError):
            s.evaluate([x,x],np.ones((2,4)))
        x[0,1] = np.nan
        with self.assertRaises(ValueError):
            s.signs(x)
        self.assertIsNone(s.tally([])['stock']['mean_mass'])
