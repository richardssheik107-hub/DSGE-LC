"""Date alignment, independent convolution and validation of public evidence."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import marginal_timing as mt
from scripts.lc_evidence.record import read

mw,jc,mn = mt.mw,mt.jc,mt.mn


class TimeWindows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v = mt.validate(read(mt.OUT))

    def test_intersections(self):
        self.assertEqual(sum(len(c['metrics']) for c in self.v['cases'].values()),495)
        a = np.vstack([c['counts'] for c in self.v['cases'].values()])
        self.assertEqual(a[:,mt.COUNT.index('all')].sum(),1)
        z = deepcopy(self.v)
        z['cases']['same_all']['counts'][0][mt.COUNT.index('all')] = mw.N
        with self.assertRaises(ValueError):
            mt.validate(z)

    def test_independent_dates(self):
        z,a = mn.one('214_buffer',list(mn.cases())[50])
        self.assertTrue(z['supported'])
        p = mw.panels(a)
        rng = np.random.default_rng(610)
        eps = 2*rng.integers(0,2,size=(69,4),dtype=np.int8)-1
        direct = np.stack([np.einsum('tjk,tk->j',a[:i+1],eps[i::-1]) for i in range(69)])
        delta = np.diff(direct,axis=0)
        q = dict(p=delta[36:63,0],q=delta[36:63,1],lag=delta[35:62,0],
                 relative=delta[36:63,11]-delta[36:63,10],
                 p_s=delta[52:,0],q_s=delta[52:,1],stock=delta[52:,2],
                 current=delta[47:67,0],spread=direct[48:68,4]-direct[48:68,0],
                 future=delta[48:68,0],surprise=direct[49:69,0]-direct[48:68,4])
        caps = jc.ceiling(p)
        for k,x in q.items():
            np.testing.assert_allclose(p[k]@eps.ravel(),(x-x.mean())/np.sqrt(len(x)-1),atol=1.e-13)
            if k in caps:
                self.assertLessEqual(x.std(ddof=1),caps[k]+1.e-13)
        direct = [np.corrcoef(q[i],q[j])[0,1] if key!='ratio' else q[i].std()/q[j].std()
                  for key,(i,j) in zip(mw.METRICS,mw.PAIRS,strict=True)]
        np.testing.assert_allclose(direct,mw.sample(p,610,64,16)[0],atol=1.e-11)
        np.testing.assert_allclose(mw.sample(p,610,64,16),mw.sample(p,610,64,64),atol=1.e-12)

    def test_holdout(self):
        x = np.zeros((4,10))
        x[:,0] = [0.,2.,3.,4.]
        t = np.zeros((3,10))
        t[:,0] = 3.
        t[:,4] = [-4.,5.,0.]
        c = jc.compare(np.zeros(10),np.ones(10),x,t)
        self.assertEqual(c['routes'],[2,2,2])
        self.assertEqual(c['shape'],[1,0,2])
        self.assertEqual(c['stock'],[0,0,4])

    def test_delay_timing(self):
        u = mn.mr.Margins(mn.mr.design('same_all'))
        c = list(mn.cases())
        for i,source in [(0,[1.]),(1,[0.,1.]),(2,[0.,0.,1.]),(3,[.75,.25])]:
            h = mn.queue(u,c[i])
            np.testing.assert_allclose(h['weights'][0],source)
            self.assertEqual(h['B'][0,0],source[0])
            np.testing.assert_allclose(h['R'][0],source[1:])
