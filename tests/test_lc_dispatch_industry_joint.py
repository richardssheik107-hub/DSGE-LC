import unittest

import numpy as np

from scripts.lc_evidence import dispatch_industry_joint as j


class JointDesign(unittest.TestCase):
    def test_legacy_pipeline(self):
        # Unrestricted relative initial stocks. The two starts at t=0,1 differ by line.
        p = (.97,.45,.8)
        G = j.co._design(10,p)
        x = np.ones((G.shape[1],2))
        x[:5,0] *= 2.
        x[5:,0] *= 4.
        q = G@x
        z = j.contrasts(q,q,list(range(10)),.97)
        self.assertAlmostEqual(z['lower'],.8)
        self.assertAlmostEqual(z['upper'],.8)
        x[7:,0] = 1.
        q = G@x
        z = j.contrasts(q,q,list(range(10)),.97)
        self.assertGreater(z['lower'],z['upper'])

    @staticmethod
    def panel():
        return dict(chart=dict(lo=np.ones((2,2))*9,hi=np.ones((2,2))*11,
                               center=np.ones((2,2))*10,**j.overlap.geometry(.5,100.)),
                    quo=dict(half=dict(lo=np.ones((2,2))*10,hi=np.ones((2,2))*10)))

    def test_shared_edge(self):
        p = self.panel()
        p['quo']['half']['lo'][:] = p['quo']['half']['hi'][:] = 10.4
        _,v = j.geometry(p,'half')
        self.assertEqual((v['independent'],v['axis'],v['shared']),(0,0,2))
        self.assertFalse(j.chart_phase(p,'half',0.)['feasible'])
        self.assertTrue(j.chart_phase(p,'half',v['radius']+1.e-9)['feasible'])

    def test_axis_changes_are_forbidden(self):
        p = self.panel()
        for a in p['quo']['half'].values():
            a[0] = 10.28
            a[1] = 9.72
        _,v = j.geometry(p,'half')
        self.assertEqual(v['shared'],0)
        self.assertGreater(v['radius'],0.)
        self.assertFalse(j.chart_phase(p,'half',0.)['feasible'])

    def test_replay(self):
        p = self.panel()
        self.assertTrue(j.chart_phase(p,'half',0.,(.97,.45,.8))['feasible'])

    def test_exact_axis_for_heterogeneous_centres(self):
        rng = np.random.default_rng(221)
        for _ in range(20):
            p = self.panel()
            C = p['chart']['center']
            L = C+rng.uniform(-.9,.9,C.shape)
            p['quo']['half'] = dict(lo=L,hi=L+.15)
            _,v = j.geometry(p,'half')
            e = v['radius']
            self.assertTrue(j.chart_phase(p,'half',e+1.e-8)['feasible'])
            if e>1.e-6:
                self.assertFalse(j.chart_phase(p,'half',e-1.e-6)['feasible'])
