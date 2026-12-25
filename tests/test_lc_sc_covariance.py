import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import sc_covariance as cv
from scripts.lc_evidence.record import read,require,rows


def verify(out):
    v = cv.validate(read(cv.OUT))
    data = rows(out/'histories.csv',v['local_sha256']['histories.csv'])
    require(len(data)==24*256,'Population')
    eps = np.array(list(itertools.product([-1.,1.],repeat=4)))
    # Verify sign order directly against the registered branch matrix.
    m = cv.se.sp.rp.jp.ja.Joint(dict(s=4,label='separate'))
    np.testing.assert_array_equal(eps,m.eps)
    factors = np.c_[np.repeat(eps,16,axis=0),np.tile(eps,(16,1))]
    archive = {}
    for c in v['cases']:
        key = (c['timing'],c['label'],c['weight'])
        z = [a for a in data if (a['timing'],a['label'],float(a['weight']))==key]
        require([(int(a['prior']),int(a['now'])) for a in z]==list(itertools.product(range(16),repeat=2)),
                'All innovations')
        x = np.array([[float(a[k]) for k in cv.PLAN['names']] for a in z])
        archive[key] = x
        d = x-archive[key[0],'base',key[2]]
        require(np.sum(d[:,0]*d[:,2]<0.)==c['opposite'],'Same histories')
        np.testing.assert_allclose(d.mean(0),c['difference'],atol=1.e-14,rtol=0.)
        B = np.array([.5*(x[a==1].mean(0)-x[a==-1].mean(0)) for a in factors.T])
        np.testing.assert_allclose(B,c['coefficient'],atol=1.e-14,rtol=0.)
        for (i,j),item in zip(cv.PLAN['pairs'],c['summary'],strict=True):
            u = x[:,[i,j]]
            scale = u.std(0).prod()
            score = np.corrcoef(u.T)[0,1]
            inside = np.mean([np.cov(y.T,ddof=0)[0,1] for y in np.split(u,16)])/scale
            parts = B[:,i]*B[:,j]/scale
            np.testing.assert_allclose(item['past_current'],[score-inside,inside],atol=1.e-12,rtol=0.)
            np.testing.assert_allclose(item['pieces'],[*parts,score-parts.sum()],atol=1.e-12,rtol=0.)


class Calendar(unittest.TestCase):
    def test_report(self):
        v = cv.validate(read(cv.OUT))
        self.assertEqual(len(v['cases']),24)

    def test_known_signal(self):
        eps = np.array(list(itertools.product([-1.,1.],repeat=8)))
        a,b,c,d = eps[:,[0,2,4,5]].T
        x = np.c_[a+b,a-b,c,d,c*d]
        r = cv.decomposition(x,eps)['summary']
        self.assertAlmostEqual(r[0]['r'],0.)
        self.assertAlmostEqual(r[0]['pieces'][0],.5)
        self.assertAlmostEqual(r[0]['pieces'][2],-.5)

    def test_duplicate(self):
        a = np.ones((256,8))
        with self.assertRaises(ValueError):
            cv.decomposition(a[:,:5],a)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        verify(Path(sys.argv[2]))
    else:
        unittest.main()
