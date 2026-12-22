"""Coverage mixtures, projection bounds and all-cohort timing."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.lc_evidence import settlement_envelope as e
from scripts.lc_evidence.record import read

b = e.sb


class ReportingBounds(unittest.TestCase):
    def test_projection(self):
        tri = np.array([[0.,0.],[1.,0.],[0.,1.],[.1,.1]])
        self.assertAlmostEqual(b.distance(tri,np.array([.4,.4])),0.)
        self.assertAlmostEqual(b.distance(tri,np.array([1.,1.])),2**(-.5))
        self.assertAlmostEqual(b.distance(tri[:2],np.array([-.3,.4])),.5)
        self.assertAlmostEqual(b.distance(tri[:1],np.array([-.3,.4])),.5)

    def test_cumulative_population(self):
        m = np.array([.25,.1]+[.3]*6+[.4]*6)
        W = b.clipped(m,b.vertices(6,6),.51)
        self.assertAlmostEqual(max(W@m),.51)
        self.assertAlmostEqual(min(W@m),.25)
        self.assertTrue((np.diff(W[:,2:8],axis=1)<=1.e-12).all())
        self.assertTrue((np.diff(W[:,8:],axis=1)<=1.e-12).all())
        # One half of all toll receipts remains for one month, no other waiting.
        target = np.array([1.,1.,.5]+[0.]*11)
        d = np.array([.2,-.9,1.,-.6,.2,.1,.5,-.4,1.,-.3,.2,.2,.5,-.1])
        self.assertLessEqual(target@d,max(W@d)+1.e-13)

    def test_long_lag(self):
        design = '214_buffer'
        _,x = b.mn.one(design,list(b.mt.PLAN['spec'])[59])
        m = b.mn.mr.Margins(b.mn.mr.design(design))
        z = e.project(m,x)
        r = e.exposures(m,x)
        p,q = b.mn.ms.dm.dt.changes(x,53,69)[:2]
        for lag in [0,1,6,11,32,50,66,68]:
            delayed = np.pad(r,((lag,0),(0,0),(0,0)))[:69]
            a = b.mn.ms.dm.dt.changes(delayed,53,69)
            direct = np.column_stack([a@p/np.linalg.norm(p)/np.linalg.norm(q),a@q/(q@q)])
            np.testing.assert_allclose(z[lag],direct,atol=1.e-11)

    def test_enlargement(self):
        v = e.validate(read(e.OUT))
        s = b.validate(read(b.OUT))
        old = read(b.mt.OUT)
        total = 0
        for k,rows in v['cases'].items():
            for i,a in enumerate(rows):
                z = old['cases'][k]['metrics'][i][b.mt.PLAN['keys'].index('now')]
                if z>=old['market']['chain']['now']:
                    total += 1
                    self.assertGreater(min(a['stale'][2:]),.19)
                for j,name in enumerate(b.PLAN['markets']):
                    self.assertLessEqual(a['survival'][j+2],s['cases'][k][i][name]['all6'][5]+1.e-9)
        self.assertEqual(total,46)
        u = deepcopy(v)
        u['cases']['same_all'][0]['arbitrary'][3] += 20.
        with self.assertRaises(ValueError):
            e.validate(u)
