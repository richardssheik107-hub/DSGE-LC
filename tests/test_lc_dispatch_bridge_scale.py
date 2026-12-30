"""#958. Unit conversions, stock identities, mistaken joins and signed results."""
from unittest import TestCase

import numpy as np

from scripts.lc_evidence import dispatch_bridge_scale as s


def panel(start,end):
    z = np.zeros((1,15))
    z[0,10:14] = [*end,*start]
    z[0,1:3] = np.log(np.array(end)/start)
    z[0,14] = .5
    z[0,8] = np.log((end[0]+.99*start[1]-end[1]-.5)/start[0])
    return z


class BridgeScale(TestCase):
    def test_same_scale(self):
        a = panel([2.,1.],[2.3,.9])
        parts = s.compare(a,a,1.,2.)
        for row in parts.values():
            np.testing.assert_allclose(row['terms'],0.)
            np.testing.assert_allclose(row['splice'],a[:,1:3])
        np.testing.assert_allclose(s.weight(np.array([2.]),np.array([2.])),.5)

    def test_false_build(self):
        a = panel([2.,1.],[2.3,.9])
        b = panel([2.5,1.3],[2.6,1.1])
        x = s.compare(a,b,.75,2.)
        self.assertLess(b[0,2],0.)
        self.assertGreater(x['common']['splice'][0,1],0.)
        self.assertLess(x['own']['splice'][0,1],0.)
        for row in x.values():
            self.assertAlmostEqual(sum(row['terms']),b[0,2]-a[0,2])
        np.testing.assert_allclose(x['own']['splice']-x['common']['splice'],np.log(.75))

    def test_invalid_scale_or_ledger(self):
        a = panel([2.,1.],[2.3,.9])
        with self.assertRaises(ValueError):
            s.compare(a,a,0.,2.)
        a[0,14] += .02
        with self.assertRaises(ValueError):
            s.ledger(a)

    def test_joint_sign_and_band(self):
        y = np.array([.02,-.004])
        row = s.measure(np.array([[.02,.001],[.04,-.004]]),y)
        self.assertFalse(row['support'])
        self.assertEqual(row['mass'],0.)

    def test_receipt(self):
        z = s.read(s.PUBLIC)
        s.verify(z)
        self.assertEqual([z['full']['methods'][k]['builds'] for k in s.METHODS],
                         [[0,0],[0,0],[2,6],[3,7]])
        z['full']['methods']['reset']['builds'] = [1,1]
        with self.assertRaises(ValueError):
            s.verify(z)
