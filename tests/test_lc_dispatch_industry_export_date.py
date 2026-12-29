import unittest
import numpy as np
from scripts.lc_evidence import dispatch_industry_export_date as e


class TimeTest(unittest.TestCase):
    def test_common(self):
        d = e.change(np.ones(3),np.full(3,1.5))
        self.assertAlmostEqual(d['across'],0.)
        self.assertAlmostEqual(d['common'],np.log(1.5))

    def test_boundary(self):
        d = e.change(np.ones(3),np.exp([.1,.1,.02]))
        self.assertAlmostEqual(d['across'],.08)
        self.assertAlmostEqual(d['curvature'],.08)
        self.assertAlmostEqual(d['both'],.08)

    def test_relative_control(self):
        d = e.change(np.ones(3),np.exp([.2,.1,.02]))
        self.assertGreater(d['across'],0.)
        self.assertLess(d['curvature'],0.)

    def test_gate(self):
        z = {m:{s:dict(across=1,curvature=1) for s in ('first','after')} for m in ('close','settle')}
        self.assertEqual(e.gate(z),'consistent')
        z['close']['first']['curvature']=0
        self.assertEqual(e.gate(z),'conflict')
        z['settle']['after']=None
        self.assertEqual(e.gate(z),'missing')
