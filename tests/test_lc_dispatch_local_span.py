import unittest
import numpy as np
from scripts.lc_evidence import dispatch_local_span as m


class SpanChecks(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(26)
        self.j=rng.standard_normal((22,4,8))
        self.y=rng.standard_normal((22,4))

    def test_only_fourth(self):
        z=m.remove(self.j)
        np.testing.assert_array_equal(z[:,:3],self.j[:,:3])
        np.testing.assert_allclose(z[:,3].mean(0),0.,atol=1.e-15)
        np.testing.assert_allclose(m.remove(z),z,atol=1.e-15)
        np.testing.assert_allclose(m.remove(self.y)[:,3].mean(),0.,atol=1.e-15)

    def test_concentrated(self):
        self.j[:,:,-1]*=.00001
        self.j[:,3,-1]+=1.
        r=m.intercept(self.j)
        self.assertGreater(r['energy_mean'],.99999)
        self.assertGreater(r['removed_kappa'],10000)
        self.assertEqual(r['removed_weak'],1)
        self.assertGreater(r['removed_loading'],.999)

    def test_in_span_and_cutoff(self):
        r=m.span(np.diag([1.,.0001]),np.array([1.,1.]))
        self.assertAlmostEqual(r['share'],1.)
        self.assertAlmostEqual(r['strong'],.5)
        self.assertEqual(r['retained'],1)
        self.assertEqual(m.span(self.j,np.ones((22,4)))['rank'],8)

    def test_same_sd(self):
        result=m.compare(self.j,self.y)
        self.assertEqual(result['full']['fixed'],result['full']['sample'])
        self.assertEqual(len(m.SETS['leave_two']),231)
        with self.assertRaises(ValueError):
            m.scaled(self.j,self.y,np.zeros(4))

    def test_outer(self):
        v=m.geometry(self.j,self.y,self.y+.011,.001)
        self.assertEqual(v['joint'],0)
        self.assertLessEqual(v['q_floor'],v['q_base'])
        self.assertGreaterEqual(v['possible'],v['joint'])
