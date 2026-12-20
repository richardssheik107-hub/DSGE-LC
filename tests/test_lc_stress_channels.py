"""Portable checks for the algebra and the matched-state record. No private inputs required."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.lc_evidence import stress_channels as sc


class TestAttribution(unittest.TestCase):
    def test_cube_partition_and_bond_financing(self):
        x = np.arange(120,dtype=float).reshape(6,20)
        anchor = np.arange(30.,50.)
        original = x.copy()
        cube = dict(sc.variations(x,anchor))
        np.testing.assert_array_equal(x,original)
        self.assertEqual(list(cube),sc.MASK+sc.EXTRA)
        for i,k in enumerate(sc.MASK):
            keep = [c for j,cols in enumerate(sc.BLOCKS.values()) if i & (1<<j) for c in cols]
            expect = np.tile(anchor,(len(x),1))
            expect[:,keep] = x[:,keep]
            np.testing.assert_array_equal(cube[k],expect)
        y = cube['offset_I_with_W']
        np.testing.assert_allclose(y[:,11:14].sum(1),x[:,11:14].sum(1))
        np.testing.assert_allclose(y[:,12],anchor[12])
        np.testing.assert_array_equal(y[:,13:],x[:,13:])
        np.testing.assert_array_equal(cube['reset_bonds'][:,14:17],x[:,14:17])
        np.testing.assert_array_equal(cube['reset_contracts'][:,11:14],x[:,11:14])

    def test_signed_interactions(self):
        d = np.zeros((16,3,2))
        d[0],d[1],d[4],d[7],d[13] = 3.,-4.,2.,7.,-5.
        f = np.array([sum(d[j] for j in range(16) if j&k==j) for k in range(16)])
        actual,err = sc.decompose(f)
        np.testing.assert_allclose(actual,d)
        self.assertEqual(err,0.)
        np.testing.assert_allclose(actual[3::2].sum(0),f[15]-f[14]-f[1]+f[0])
        with self.assertRaises(ValueError):
            sc.decompose(f[:-1])

    def test_symmetric_euler_difference(self):
        rng = np.random.default_rng(42)
        p = np.arange(1.,17.)
        p /= p.sum()
        c = rng.uniform(.5,1.5,5)
        f = rng.uniform(.5,1.5,(5,16))
        dc = rng.normal(0,.02,(5,4))
        df = rng.normal(0,.02,(5,16,4))
        db = rng.normal(0,.02,(5,4))
        c1,f1 = c+dc.sum(-1),f+df.sum(-1)
        actual = sc.euler_bridge(p,.99,c,c1,f,f1,dc,df,db)
        target = db.sum(-1)-.99*((c1[:,None]/f1)**2-(c[:,None]/f)**2)@p
        np.testing.assert_allclose(actual.sum(-1),target,atol=1e-14,rtol=0.)
        reverse = sc.euler_bridge(p,.99,c1,c,f1,f,-dc,-df,-db)
        np.testing.assert_allclose(reverse,-actual,atol=1e-15)

    def test_out_of_domain_is_not_a_zero_residual(self):
        bad = dict(valid=False,peak=None,binding='domain',floor=-.02,free=.01,
                   investment=-.02,current_j=-.02,settlement=0.,
                   I=None,stock=None,dual=None,mature=None)
        good = dict(valid=True,peak=1e-10,binding='I',floor=.001,free=.01,
                    investment=.02,current_j=.02,settlement=0.,
                    I=1e-10,stock=1e-11,dual=0.,mature=0.)
        result = sc.metrics([bad,good],[True,True])
        self.assertEqual((result['n'],result['domain'],result['failed']),(2,1,1))
        self.assertEqual(result['I']['n'],1)
        self.assertEqual(result['negative_j'],1)
        self.assertEqual(result['I']['median'],1e-10)
        absent = sc.metrics([bad],[True])
        self.assertIsNone(absent['peak'])
        self.assertEqual(absent['I']['n'],0)

    def test_mean_and_covariance(self):
        p = SimpleNamespace(beta=.98,gamma=[1,2,2,2],alpha_q=.01,nu_q=2,storage_linear=.1,
                            storage_quadratic=.3,congestion=.4,depreciation=.025)
        weights = np.array([.1,.2,.3,.4])
        m = SimpleNamespace(p=p,prob=weights,loss=.97,share=.2)
        z = dict(consumption=np.ones((1,4)),bond_price=np.array([.99]),spot=np.array([2.]),
                 q=np.array([2.]),capacity=np.array([3.]),U=np.array([.7]),inv=np.array([.2]),
                 j=np.array([.3]),shadow=np.ones((1,5)))
        f = dict(consumption=np.arange(16,dtype=float).reshape(4,4)/20+1.,
                 spot=np.arange(4.)+.1,U=np.arange(4.)/5,shadow=np.arange(20.).reshape(4,5))
        out = sc.sdf_split(m,z,f)
        sdf = p.beta/f['consumption'][:,1]**2
        a = [2-.2*.7+.1+.3*.2,1-.01*2/3*(2/3)**3,1+.4*.3]
        y = [.97*(f['spot']+.8*f['U']),.975*f['shadow'][:,0],f['shadow'][:,3]]
        for key,initial,payoff in zip(('stock','mature','build'),a,y,strict=True):
            common,rest = out[key]
            self.assertAlmostEqual(common[0],(.99-weights@sdf)*(weights@payoff))
            self.assertAlmostEqual(common[0]+rest[0],initial-weights@(sdf*payoff))


class TestArchivedAttribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = sc.validate(sc.read(sc.OUT))

    def test_archive_population(self):
        r = self.ref
        self.assertEqual(r['n'],95+40*3-6)
        self.assertEqual(r['distinct'],184)
        self.assertEqual(r['table']['failures'][sc.FULL]['binding'],{sc.rp.PRODUCER:95})
        self.assertEqual(r['table']['controls'][sc.FULL]['failed'],0)
        self.assertEqual(sorted(t['n'] for t in r['paths'].values()),[4,5,10,21,22,33])
        self.assertEqual(r['table']['failures'][sc.FULL]['stock']['over'],64)
        self.assertEqual(r['table']['failures'][sc.FULL]['dual']['over'],14)

    def test_reject_unsafe_summary(self):
        for field,value in [('distinct',185),('paths',{}),('source',{}),('errors',{'factor':1.})]:
            r = deepcopy(self.ref)
            r[field] = value
            with self.assertRaises(ValueError):
                sc.validate(r)
        r = deepcopy(self.ref)
        r['table']['failures'][sc.FULL]['failed'] = 0
        with self.assertRaises(ValueError):
            sc.validate(r)
        r = deepcopy(self.ref)
        r['paths']['stress11']['worst']['risk4'] += 1e-4
        with self.assertRaises(ValueError):
            sc.validate(r)

    def test_same_pricing_mean_and_domain(self):
        d = self.ref['discount']['failures']
        self.assertEqual(d['stock']['raw']['over'],64)
        self.assertEqual(d['stock']['mean']['over'],64)
        self.assertEqual(d['stock']['other']['over'],0)
        self.assertEqual(d['mature']['other']['over'],11)
        self.assertEqual(d['build']['other']['over'],12)
        for name,t in self.ref['table'].items():
            for k in ('anchor','W','MKX',sc.FULL):
                self.assertEqual(t[k]['domain'],0)
            self.assertGreater(sum(t[k]['domain'] for k in sc.MASK),0)
            self.assertLess(self.ref['contrasts'][name]['I']['complete'],t[sc.FULL]['n'])
