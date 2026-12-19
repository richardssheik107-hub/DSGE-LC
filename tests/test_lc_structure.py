"""Portable checks. Full histories and industry inputs stay outside Git."""
import itertools
import unittest

import numpy as np

from scripts.lc_evidence import load_test as load, observability as obs, structure_run as run


class Load(unittest.TestCase):
    def test_monotonicity_and_ties(self):
        u = np.array([52.,51.,52.,49.,53.])
        g = np.array([2.,7.,3.,9.,10.])
        result,flags = load.monotone(u,g)
        self.assertEqual(result['range'],7.)
        self.assertFalse(flags[1,3])
        self.assertFalse(flags[2,0])
        free = max(len(s) for n in range(1,len(g)+1) for s in itertools.combinations(range(len(g)),n)
                   if not flags[np.ix_(s,s)].any())
        self.assertEqual(result['omit'],len(g)-free)

    def test_load_and_adjustment(self):
        u = np.array([43.,61.,83.,82.])
        z = np.array([-1.,2.,-1.,0.])
        g = -3+4*(u/100)**2+0.5*z
        self.assertAlmostEqual(load.power(u,g,z,'current')['width'],0.,places=7)
        self.assertGreater(load.power(u,g,z,'static')['width'],1.0)


class Measurement(unittest.TestCase):
    def test_ar_state_and_support(self):
        shocks = np.array(list(itertools.product([-1.,1.],repeat=5))).T
        a = obs.ar_load(.75,.01,5,0,False)
        s = a[:,:5]@shocks
        self.assertLess(abs(s[1:]-.75*s[:-1]-.01*shocks[1:]).max(),1e-16)
        for k,t in [('rho',.75),('sigma',.01)]:
            self.assertTrue((obs.support(k,s)==t).all())
        self.assertTrue(np.allclose(obs.ar_load(.75,.01,5,0,True),np.diff(a,axis=0)))

    def test_known_price_component(self):
        fs = obs.fs
        raw = fs.raw_load(np.random.default_rng(401).normal(size=(fs.T,4,4))*.01)
        old = raw.copy()
        corrected = obs.panel(raw,'complete')
        corrected[-34:] -= .5*corrected[:34]
        self.assertTrue(np.allclose(corrected,obs.panel(raw,'direct')))
        self.assertTrue(np.array_equal(raw,old))


class Switch(unittest.TestCase):
    def test_scope(self):
        k = run.planned()
        self.assertEqual(k['iid'],512*69)
        self.assertEqual(k['suffix'],256*69)
        self.assertEqual(k['children'],k['inherited_bad'])
        self.assertEqual(k['old_bad']+k['short_bad'],463)
        self.assertEqual(k['short'],sum((h+24)*32 for h in (1,6,12,18,24)))
        new = run.PLAN['iid']+[run.PLAN['suffix_seed']]
        old = run.ck.wp.PLAN
        self.assertFalse(set(new)&set(old['iid']+[old['suffix_seed']]))
        self.assertEqual(len(set(new)),9)
        self.assertEqual((run.PLAN['raw'],run.PLAN['settlement']),(1e-8,1e-12))

    def test_jacobian_column(self):
        rng = np.random.default_rng(189)
        z,d = rng.normal(size=(2,9,14)),rng.normal(size=(2,18,9,18))
        levels = rng.uniform(.8,1.2,(2,9,3))
        fit = run.ck.fit
        a = fit.design((np.zeros((2,18)),d,z,levels))
        self.assertEqual(a.shape,(36,3028))
        zprod = fit.cubic(z.reshape(-1,14),levels.reshape(-1,3))[:,231].reshape(2,9)
        expected = np.einsum('ijk,ik->ij',d[:,:,:,8],zprod)
        self.assertTrue(np.allclose(a[:,fit.OLD+231],expected.ravel()))

    def test_published(self):
        a = run.validate(run.read(run.RECEIPT))
        self.assertFalse(a['solo']['can_reconsider_joint'])
        self.assertEqual(a['site']['original_96_linear']['E07']['both_gain'],180)
        self.assertEqual(a['load']['windows']['all']['n'],29)
        self.assertEqual(a['material']['months'],26)
        self.assertEqual(a['switch']['previously_only_W'],85)
        self.assertFalse(a['switch']['passed'])
        self.assertEqual(a['switch']['samples']['suffix']['failures'],50)
        self.assertFalse(a['observation']['replaces_gate'])
