import itertools
import unittest

import numpy as np

from scripts.lc_evidence import dispatch_support_mixture as m


class HiddenMixture(unittest.TestCase):
    def test_one_calendar_and_triple(self):
        rows = [np.arange(64)%3,np.arange(512)%5,np.arange(64)%2]
        expected = []
        for a,b,c,d in itertools.product(range(8),repeat=4):
            expected.append(rows[0][8*a+b]+rows[1][64*a+8*b+c]+rows[2][8*c+d])
        tally = m.counts(rows)
        np.testing.assert_array_equal(tally[0],np.bincount(expected))
        self.assertEqual(m.mass(tally),4096)
        band = m.error_band([z.astype(float)-1.06 for z in rows])
        prop = np.mean(np.array(expected)>=3.18)
        self.assertLessEqual(band['lower'],prop)
        self.assertGreaterEqual(band['upper'],prop)

    def test_more_than_64_bits(self):
        zeros = [np.zeros(64,dtype=int)]*23
        zeros[5] = np.zeros(512,dtype=int)
        self.assertEqual(m.mass(m.counts(zeros)),2**72)
        self.assertEqual(m.error_band(zeros)['counts'],[0,2**72,2**72])
        self.assertEqual(m.error_band([r+1 for r in zeros])['lower'],1.)

    def test_ambiguity(self):
        path = [np.arange(64,dtype=np.int64)%2]*4
        self.assertEqual(m.error_band([p-.49 for p in path])['counts'][:2],
                         [11*2048,11*2048])

    def test_timing(self):
        z = np.ones(64)
        a = m.align(['2025-03','2025-05'],[z,z])
        self.assertEqual(len(a),3)
        self.assertTrue((a[1]==0).all())
        self.assertEqual(len(m.align(['2026-03'],[np.ones(512)])),2)
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            m.align(['2026-03'],[z])

    def test_energy_one_point(self):
        x = np.ones((8,6))
        y = dict(close=x[0],settle=x[0])
        for key,cols in m.SETS.items():
            inner,actual = m.emissions(x,x/100,y,cols)
            np.testing.assert_allclose(actual[:,0],0.)
            for z,base in inner:
                np.testing.assert_allclose(z,-np.sqrt(len(cols))/50)
                np.testing.assert_allclose(base,0.,atol=1.e-14)

    def test_hidden_truth(self):
        rng = np.random.default_rng(971)
        x = rng.normal(size=(64,6))
        y = dict(close=x[0],settle=x[5])
        dx = .01*rng.normal(size=x.shape)
        a,obs = m.emissions(x,dx,y,m.SETS['both'])
        b,alt = m.emissions(x[::-1],-dx[::-1],y,m.SETS['both'])
        np.testing.assert_allclose(a[0][0],b[1][0][::-1],atol=1.e-12)
        np.testing.assert_allclose(obs[:,1],alt[:,2])
        self.assertLess(a[0][0].mean(),0.)

    def test_log_precision(self):
        z = np.array([[5.,.1],[6.,.05],[8.,.1],[7.,.3]])
        peak = m.exposure(z.ravel())
        v = []
        for s in itertools.product([-1.,1.],repeat=4):
            d = np.log((z[:,0]+z[:,1]*s)/z[:,0])
            v.append(np.linalg.norm(d[1::2]-d[::2]))
        self.assertAlmostEqual(max(v),peak)

    def test_signed(self):
        if not m.PUBLIC.is_file():
            self.fail('Missing signed comparison')
        m.verify(m.read(m.PUBLIC))
