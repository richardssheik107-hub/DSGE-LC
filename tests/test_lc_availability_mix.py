"""Independent checks of the frozen availability moment experiment."""
import copy
import unittest

import numpy as np

from scripts.lc_evidence import availability_mix as mix

geom = mix.geom


def direct(g,dates,variance):
    """Explicitly respond to a dated unit innovation at every possible month."""
    gram = np.zeros((7,7))
    for k,power in enumerate(variance):
        for start in range(69):
            a = np.zeros((69,13))
            a[start:] = g[:69-start,:,k]
            def change(j,t):
                return a[t,j]-a[t-1,j]
            rows = np.array([[change(0,t),change(1,t),change(2,t),a[t,4]-a[t,0],
                              change(0,t+1),change(0,t-1),change(11,t)-change(10,t)]
                             for t in range(*dates)])
            gram += power*np.cov(rows.T)
    return np.r_[np.diag(gram),[gram[i,j] for i,j in [
        (0,1),(0,2),(0,3),(4,3),(5,1),(1,2),(0,6),(1,6)]]]


class EquipmentMix(unittest.TestCase):
    def test_dated_impulses(self):
        rng = np.random.default_rng(7771)
        g = rng.normal(size=(69,13,6))
        variance = np.array([.2,1.,0.,4.,.003,2.])
        for dates in [(53,64),(53,68)]:
            gram = mix.moments(g,dates)
            check = direct(g,dates,variance)
            np.testing.assert_allclose(variance@gram,check,rtol=1.e-12,atol=1.e-11)
            moved = g.copy()
            moved[:,:,0] *= 7
            alt = variance.copy()
            alt[0] /= 49
            np.testing.assert_allclose(alt@mix.moments(moved,dates),check,rtol=1.e-12,atol=1.e-11)
            # The endpoint forecast uses month hi, unlike current price and quantity.
            moved = g.copy()
            moved[dates[1],0] += 1.e3
            delta = abs(mix.moments(moved,dates)-gram).max(axis=0)
            self.assertEqual(set(np.flatnonzero(delta>1.e-8)),{mix.F,mix.FB})

    def test_conditional_bound(self):
        h = np.array([-.5,.5,.5])
        c = np.array([1.,3.,2.])
        sign = np.array([0.,-1.,2.])
        solution = geom.support(c,[h],[sign])
        self.assertAlmostEqual(solution['upper'],11/6,places=7)
        np.testing.assert_allclose(geom.weights(solution['w'],3),[.5,1/3,1/6],atol=1.e-10)
        bad = copy.deepcopy(solution)
        bad['h'][0] = -1.
        with self.assertRaises(ValueError):
            geom.support_check(c,[h],[sign],bad)
        bad = copy.deepcopy(solution)
        bad['e'][0] += .02
        with self.assertRaises(ValueError):
            geom.support_check(c,[h],[sign],bad)

    def test_stock_tangent(self):
        # A normalized covariance is not a linear average of correlations.
        # Here the maximizer is interior at variance 2.5.
        v = np.array([.5,2.,4.])
        c = -.3-.12*v
        cert = geom.negative_corr(c,v,[])
        analytical = -2*np.sqrt(.3*.12)
        self.assertGreaterEqual(cert['upper'],analytical)
        self.assertAlmostEqual(cert['upper'],analytical,places=7)
        self.assertLess(max(c/np.sqrt(v)),analytical)
        bad = copy.deepcopy(cert)
        bad['slope'] *= 2.
        with self.assertRaises(ValueError):
            geom.check_negative(c,v,[],bad)

    def test_direction_certificate(self):
        for delta in [-.2,.05]:
            A = np.array([[1.,-1.],[-1.,1.]])+delta
            result = geom.maximin(A)
            self.assertAlmostEqual(result['bounds'][0],delta,places=7)
            self.assertAlmostEqual(result['bounds'][1],delta,places=7)
            fake = dict(result,z=[[1,1.]])
            with self.assertRaises(ValueError):
                geom.check_maximin(A,fake)
        with self.assertRaises(ValueError):
            geom.weights([[0,.5],[0,.5]],2)

    def test_two_window_bound(self):
        # The sharp bound needs two columns. Either separate column gives one.
        q = np.ones(2),np.array([2.,.5]),np.array([.5,2.]),np.ones(2)
        v = geom.time_bound(*q)
        self.assertAlmostEqual(v['upper'],1.25,places=7)
        np.testing.assert_allclose(geom.weights(v['w'],2),[.5,.5],atol=1.e-7)
        with self.assertRaises(ValueError):
            geom.check_time(*q,dict(v,upper=1.))
        rng = np.random.default_rng(331)
        for _ in range(6):
            p,x,t,y = np.exp(rng.normal(0,.8,size=(4,7)))
            v = geom.time_bound(p,x,t,y)
            w = rng.dirichlet(np.full(7,.15),size=4000)
            ratio = np.sqrt(((w@x)/(w@p))/((w@y)/(w@t)))
            self.assertGreaterEqual(v['upper'],ratio.max())

    def test_public_full_grid(self):
        record = mix.validate(mix.read(mix.OUT))
        self.assertEqual(len(record['cases']),7)
        self.assertEqual(len(mix.SHOCKS),51)
        self.assertEqual(record['plan']['calendar'],{'short':[53,64],'extended':[53,68]})
        self.assertEqual(record['plan']['innovations'][:3],['z_omega','z_m','z_pj'])
        for item in record['cases'].values():
            for k,period in item['periods'].items():
                g = np.array(period['moments'])
                self.assertEqual(g.shape,(51,15))
                # Reconstruct actual nonnegative signal weights from a price-share witness.
                src = record['targets'][k]
                for survey,signs in period['signs'].items():
                    for kind,tests in signs.items():
                        for scope,test in tests.items():
                            pair = mix.direction_check(g,src[survey],kind,scope,test)
                            if pair is None:
                                self.assertLess(test['bounds'][1],0.)
                                continue
                            price,a = pair
                            variance = price/g[:,0]
                            self.assertGreater(min(variance[:3]),0.)
                            if kind=='native_fixed':
                                np.testing.assert_allclose(variance[:3]/variance[0],1.,atol=1.e-12)
                            np.testing.assert_allclose(mix.profile(variance@g),a,rtol=1.e-10,atol=1.e-10)
                self.assertAlmostEqual(period['native'][10],np.sqrt(sum(g[:3,6])/sum(g[:3,0])))
                if k=='extended':
                    # Mandatory signals follow already from three production
                    # signs and a lower bound for relative output volatility.
                    h = g/g[:,0,None]
                    ge = np.array([h[:,7],-h[:,13],-h[:,14],
                                   h[:,6]-src['monthly'][10]**2])
                    for key,indices in [('z_omega',[0]),('sc',range(3,19)),('mica',range(19,35))]:
                        cert = period['support']['need_'+key]
                        mask = np.isin(np.arange(51),list(indices)).astype(float)
                        upper = (np.array(cert['h'])@ge-mask).max()
                        self.assertLess(upper,-.003)
                        self.assertAlmostEqual(-upper,mix.bounds(period)['need_'+key],places=7)
                else:
                    self.assertGreater(min(g[:,10]/g[:,0]),0.)
        case = record['cases']['same_all']['periods']['extended']
        forged = copy.deepcopy(case)
        forged['moments'][1][mix.Q] *= 2.
        with self.assertRaises(ValueError):
            mix.check_window(forged,record['targets']['extended'])


if __name__=='__main__':
    unittest.main()
