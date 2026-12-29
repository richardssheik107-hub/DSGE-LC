import unittest

import numpy as np

from scripts.lc_evidence import dispatch_hours_expectation as e


def tree(j):
    """Known spot innovations, nonconstant one-step discount rates."""
    v = [np.zeros((8**h,32)) for h in range(j+3)]
    eps = np.linspace(-1.,1.,8)
    for h in range(1,j+3):
        z = np.tile(eps,8**(h-1))
        v[h][:,10] = .01*z + .003*v[h-1][:,10].repeat(8)
    sign = np.tile(np.sign(eps),8**(j-1))
    v[j+1][:,4] = .04*sign.repeat(8)+.15*np.tile(eps,8**j)
    v[j+2][:,4] = -.03*sign.repeat(64)+.19*np.tile(eps,8**(j+1))
    for h in range(j+1,-1,-1):
        w = np.exp(-2*v[h+1][:,10]).reshape(-1,8)
        v[h][:,5] = np.log(np.average(np.exp(v[h+1][:,4]).reshape(-1,8),weights=w,axis=1))
        v[h][:,6] = 2*v[h][:,10]+np.log(w.mean(1))
    return v


class Expectations(unittest.TestCase):
    def test_distinct_maturities_and_log_order(self):
        for j in (1,2):
            y = e.decompose(tree(j),j)
            sign = np.sign(np.linspace(-1.,1.,8))
            expected = np.tile(np.outer(sign,[.04,-.03]),(8**(j-1),1))
            e.near(y['mean_log'],expected)
            e.near(y['log_mean'],expected-np.log(np.cosh([.04,.03])))
            self.assertTrue((y['jensen'] < 0.).all())
            e.near(y['mark'],y['mean_log']+y['jensen']+y['pricing'])

    def test_both_laws_and_both_legs(self):
        v = tree(2)
        l = e.decompose(v,2)['mark']
        for reverse in (False,True):
            out = e.witness(v,2,l,reverse)
            self.assertEqual(out.shape,(8,6))
            self.assertGreater(out[:,0].min(),0.)
            self.assertLess(out[:,1].max(),e.EPS)
            if reverse:
                self.assertGreater(out[:,2:4].min(),e.EPS)
            else:
                self.assertLess(out[:,4:6].max(),e.EPS)

    def test_no_common_interval(self):
        x = np.arange(64.).reshape(8,1,8)
        with self.assertRaises(ValueError):
            e.tilt(x,np.ones((8,1)),np.ones(8),False)

    def test_original_equations_and_ordering(self):
        for col in (5,6):
            v = tree(1)
            v[2][3,col] += .001
            with self.assertRaises(ValueError):
                e.decompose(v,1)
        v = tree(1)
        l = e.decompose(v,1)['mark']
        with self.assertRaises(ValueError):
            e.collect(v,1,l[:,::-1])
        with self.assertRaises(ValueError):
            e.decompose(v,2)

    def test_preserve_financial_state_prices(self):
        p = np.arange(1.,9.)/36.
        z = p**2
        child = np.exp(p)
        value = e.reprice(1.,child,p,z)
        e.near(value,np.average(z,weights=child**-2))
        self.assertGreater(abs(value-np.average(z,weights=p*child**-2)),.001)


if __name__ == '__main__':
    unittest.main()
