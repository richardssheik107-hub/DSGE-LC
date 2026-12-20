"""Small independently constructed response checks for the scheduled production replay."""
import unittest

import numpy as np

from scripts.lc_evidence import prepared_lines as pl
from scripts.lc_evidence.record import read


def example(h, visible):
    rng = np.random.default_rng(5803)
    load = np.zeros((69,21,4))
    load[:,[0,1,15,16],:3] = rng.normal(size=(69,4,3))*.01
    load[:,17] = load[:,1]-load[:,15]-load[:,16]
    b = .495 if visible else .99
    load[:-1,4] = (b*load[1:,1]+h*load[:-1,1])/(b+h)
    return load, dict(ratio=1.,known=visible,organize=h)


class PreparedLines(unittest.TestCase):
    def test_prior_and_revelation(self):
        for known in ([],[0],[0,1,2]):
            load, setup = example(.25,known)
            x, v = pl.replay(load,setup,[37,64])
            self.assertEqual(x.shape,(8,27,64,3))
            e = .495 if known else .99
            self.assertAlmostEqual(v['S']/v['G'],e/(e+.25))
            self.assertAlmostEqual(v['r'],(1+v['s'])/2 if known else v['s'])
            self.assertAlmostEqual(v['lag_gap'],v['lag_expected']+v['gap_surprise'])
            self.assertGreater(abs(v['S']-v['G']),.05)
            # Substituting the expected output for the actual decision breaks its FOC.
            load[:-1,4] = load[1:,1]
            with self.assertRaises(ValueError):
                pl.replay(load,setup,[37,64])

    def test_zero_and_clock(self):
        load, setup = example(0.,[0])
        x, v = pl.replay(load,setup,[37,64])
        self.assertAlmostEqual(v['S'],v['G'])
        self.assertAlmostEqual(v['lag_expected'],0.)
        np.testing.assert_allclose(x,pl.o.filters(load,37,64),atol=1.e-12)
        self.assertAlmostEqual(x[1,0,36,1],load[0,0,1])
        self.assertEqual(x[1,0,37,0],0.)

    def test_direct_pencil_vs_centering_after_convolution(self):
        load, setup = example(1.,[0,1,2])
        x, _ = pl.replay(load,setup,[37,64])
        direct = pl.bound(x)
        original = pl.la.pencils(x)
        self.assertAlmostEqual(direct['ceiling'],original[0][0],places=10)
        self.assertAlmostEqual(direct['fixed'],original[2],places=10)
        v = np.random.default_rng(5804).normal(size=(3,2))
        p,l,q,k = (x[:4]-x[:4].mean(1,keepdims=True))@v
        self.assertLessEqual(np.sum(p*l-.1*p**2-.1*k**2),direct['ceiling']*np.sum(q**2)+1.e-10)

    def test_same_case_distance(self):
        target = dict(K=[.1,.3],R=[.9,1.1],P=[1.2,1.3])
        w = dict(K=.6,R=1.4,P=1.)
        for k,r,p,answer in ((.2,1.,1.1,'all_strict'),(.6,1.,1.,'weak'),
                             (.8,1.,1.1,'mixed'),(.6,1.4,1.,'unchanged'),(.7,1.4,1.,'worse')):
            self.assertEqual(pl.paired(dict(K=k,R=r,P=p),w,target,['K','R','P']),answer)

    def test_branch_upper_vs_all_joint_corners(self):
        from itertools import product
        rng = np.random.default_rng(761)
        q,k = rng.normal(size=(2,5))
        yl,yh,kl,kh = q-.025,q+.025,k-.04,k+.04
        box = yl,yh,kl,kh,q,kl,kh
        H = pl.la.center_matrix(len(q))
        lam,beta,ratio = .08,.05,.25
        top,c,dev = pl.upper_cell(kl,kh,box,ratio,beta,lam)
        U = np.array(list(product(*zip(yl,yh)))) @ H.T
        C = np.array(list(product(*zip(kl,kh)))) @ H.T
        exact = np.sum(C*C,axis=1)[:,None]-2*lam*C@U.T
        factor = ratio**2-2*lam*beta
        relaxed = exact - factor*(2*U@(H@q)-np.linalg.norm(H@q)**2)
        exact -= factor*np.sum(U*U,axis=1)
        self.assertAlmostEqual(top,relaxed.max()/np.linalg.norm(H@q)**2,places=10)
        self.assertLessEqual(exact.max(),relaxed.max()+1.e-10)

    def test_published_results(self):
        v = pl.validate(read(pl.OUT))
        cases = v['cases']
        self.assertEqual([x['summary']['both'] for x in cases], [146,207,238,248])
        self.assertEqual([len(x['market'][0]['attained']) for x in cases], [8,10,11,12])
        self.assertEqual([len(x['market'][1]['attained']) for x in cases], [34,51,54,54])
        self.assertEqual([x['market'][0]['all_price_closer'] for x in cases],[[],[],[573],[861]])
        self.assertEqual([r['zero'] for r in v['examples']],[285])
        for x in cases:
            self.assertEqual(x['summary']['raw_fail'],4608)
            self.assertEqual(x['price']['separation'],18)
            self.assertGreater(x['price']['minimum'],.05)
            self.assertFalse(any(r['unresolved'] for r in x['market']))


if __name__ == '__main__':
    unittest.main()
