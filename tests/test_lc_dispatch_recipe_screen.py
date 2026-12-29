import unittest
import numpy as np

from scripts.lc_evidence import dispatch_recipe_screen as q


class InputElasticityTests(unittest.TestCase):
    def test_endpoint(self):
        g = np.linspace(-.5,.5,7)
        a,n = .25,.6
        dn,dr,dy = q.tech.ratios(g,-1.,a,n)
        np.testing.assert_allclose(dn,-g/2)
        base = (a+n*np.exp(-.5*g))/(a+n)
        np.testing.assert_allclose(np.exp(dr),base)
        np.testing.assert_allclose(np.exp(dy+n*g),base**(-a-n))

    def test_limit(self):
        g = np.linspace(-.6,.6,5)
        self.assertEqual(np.count_nonzero(q.tech.ratios(g,0.,.25,.6)),0)
        slopes = [np.array(q.tech.ratios(g,t,.25,.6)) for t in (1.e-4,-1.e-4,1.e-20j)]
        np.testing.assert_allclose((slopes[0]-slopes[1])/2.e-4,slopes[2].imag/1.e-20,
                                   rtol=3.e-8,atol=1.e-11)

    def test_center(self):
        z = q.tech.ratios(np.zeros(2),-1.,.25,.6)
        self.assertEqual(np.count_nonzero(z),0)

    def test_five_point(self):
        def f(g):
            return q.gl.Residual([np.array([1.+2*g+3*g**4])],[np.array([1.-4*g**3])])
        t = q.five(f,.001)
        self.assertAlmostEqual(t.eq[0][0],2.)
        self.assertAlmostEqual(t.transition[0][0],0.)

    def test_not_enough(self):
        a = dict(intensity=np.array([-1.,-1.]),market=np.ones((2,3)),response=[.01,.01])
        jobs = {k:a for k in q.ref.NEW}
        self.assertFalse(q.decide(jobs)['enter'])
        a['market'][1,0] = -1.
        self.assertFalse(q.decide(jobs)['enter'])
        a['market'][0,0] = -1.
        self.assertTrue(q.decide(jobs)['enter'])
        a['response'][0] = 0.
        self.assertFalse(q.decide(jobs)['enter'])

    def test_record(self):
        q.verify(q.read(q.PUBLIC))
