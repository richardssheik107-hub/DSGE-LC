import unittest

import numpy as np

from scripts.lc_evidence import price_masks as pm


class TestPrices(unittest.TestCase):
    def test_matrix_and_path(self):
        rng=np.random.default_rng(192)
        p,q=[rng.normal(size=(5,34,3)) for _ in range(2)]
        c,v=pm.ps.gram(p,q)
        w=np.array([.3,-.7,.1])
        for j in range(5):
            observed=np.cov(p[j]@w,q[j]@w)
            self.assertAlmostEqual((w@c[j]@w)/(w@v[j]@w),observed[0,1]/observed[1,1])
        self.assertAlmostEqual(pm.ps.upper(0,100),1.-.01**.01,places=12)

    def test_cone(self):
        def case(c,q):
            return dict(slope=c,relative_q=q,relative_b=0.)
        rays=[case(.3,1.),case(-.2,.5)]
        self.assertTrue(pm.po.relax(rays,case(.05,.75),2)['inside'])
        self.assertFalse(pm.po.relax(rays,case(.5,.5),2)['extra_possible'])
        self.assertTrue(pm.po.relax(rays,case(.15,.5),2)['extra_possible'])

    def test_center(self):
        t=np.tile(np.arange(12),6)
        y=pm.window.calendar(np.arange(len(t))*2.,t)
        self.assertTrue(all(abs(y[t==i].sum())<1.e-10 for i in range(12)))

    def test_archives(self):
        z=pm.validate(pm.read(pm.OUT))
        self.assertEqual(z['above'],z['n'])
        win=pm.window.validate(pm.read(pm.window.OUT))
        self.assertEqual(win['positive'],31)
        v=pm.ps.validate(pm.read(pm.ps.OUT))
        self.assertEqual((v['fixed'],v['possible']),(1,9))
        p=pm.po.validate(pm.read(pm.po.OUT))
        sims=pm.po.sp.validate(pm.read(pm.po.sp.OUT))
        self.assertEqual(sims['random_rejected'],0)
        self.assertAlmostEqual(p['target']['cov']/p['target']['vq'],v['empirical'],places=12)
        a=pm.po.sp.au
        region=a.validate(a.read(a.OUT))
        self.assertEqual(region['totals']['failed'],0)
        self.assertEqual(region['totals']['n'],253593)
