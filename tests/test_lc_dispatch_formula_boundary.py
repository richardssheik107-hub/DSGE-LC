import unittest
import numpy as np

from scripts.lc_evidence import dispatch_formula_boundary as b


class TestWorker(unittest.TestCase):
    def test_worker(self):
        e = b.project(np.array([1.,0.,.01,-.1]),np.array([0.,.4,.1,.01]),2.)
        np.testing.assert_array_equal(e,[0.,0.,.005,-.05])

    def test_complex(self):
        z = b.project(np.array([.02+1j]),np.array([.12+.1j]),2.)
        self.assertAlmostEqual(z[0],.01+.5j)

    def test_direct(self):
        r = b.read(b.PUBLIC)
        self.assertEqual(r['source'],b.signature())
        for day in b.ref.NEW:
            self.assertFalse(r['cases'][day]['solved'])
            self.assertEqual(r['cases'][day]['reversion'],0.)
