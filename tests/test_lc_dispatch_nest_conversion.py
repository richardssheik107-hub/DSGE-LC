"""#945. Price levels vs increments and leave-one diagnostics."""
from unittest import TestCase
import numpy as np

from scripts.lc_evidence import dispatch_nest_conversion as m


class Conversion(TestCase):
    def test_exact_processing_margin(self):
        p = 100.+np.arange(69.)**2
        r = m.block(p,.25*p+13.,1,52,.25,.6)
        self.assertEqual(r['loss']['dose']['rms'],0.)
        self.assertEqual(r['slopes']['origin'],.25)
        self.assertEqual(r['slopes']['loo'][0],[.25,.25])
        self.assertTrue(r['improvement'])
        self.assertGreater(r['loss']['implied_level']['rms'],0.)

    def test_bridge_and_late(self):
        p = 100.+np.arange(69.)**2
        y = .25*p+100.
        y[54] += 1.
        r = m.block(p,y,55,69,.25,.5)
        self.assertAlmostEqual(r['loss']['dose']['rms'],1./np.sqrt(14.))
        self.assertEqual(sum(j-i for i,j in list(m.BLOCKS.values())[:3]),68)

    def test_nonpositive_levels(self):
        z = m.losses(np.array([3.]),np.array([4.]),np.array([-.1]))
        self.assertIsNone(z['log_rms'])
        self.assertEqual(z['signs'],0)
        self.assertAlmostEqual(z['rms'],4.1)

    def test_missing_ratio(self):
        p = 10.+np.arange(69.)**2
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            m.block(p,p*.25,1,52,.25,.5)

    def test_receipt(self):
        self.assertEqual(set(m.verify(m.read(m.PUBLIC))),set(m.DOSES))
