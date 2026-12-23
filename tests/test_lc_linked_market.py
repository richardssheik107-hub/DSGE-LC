"""Check against an independent intercept-and-two-slopes least-squares implementation."""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import linked_market as lm
from scripts.lc_evidence.record import check_hashes, digest, read, require


def collect(group,starts,share):
    out=[]
    for t in starts:
        b=slice(t-20,t-4)
        for j in range(16):
            x,y,i,f,v=[group[k][j,b] for k in ['spot','q','inv','forward','physical']]
            h=np.column_stack([np.diff(np.log(x)),np.diff(np.log(y)),
                               np.diff(np.log(i+share*(v-i))),np.log(f[1:]/x[1:])])
            X=np.column_stack([np.ones(15),h[:,:2]])
            r=h[:,2:]-X@np.linalg.lstsq(X,h[:,2:],rcond=None)[0]
            out.append(np.r_[np.corrcoef(h.T)[np.triu_indices(4,1)],np.corrcoef(r.T)[0,1],h.std(0,ddof=1)])
    return np.asarray(out)


def local(folder):
    report=read(lm.OUT)
    require(report==read(folder/'audit.json'),'Public record')
    for key,r in report['groups'].items():
        path=folder/(key+'.npz')
        require(digest(path)==r['levels'],'Level archive')
        with np.load(path,allow_pickle=False) as z:
            levels=dict(z)
        for w,starts in [('fixed',[20,36]),('rolling',range(20,45))]:
            for name,share in lm.PLAN['shares'].items():
                a=collect(levels,starts,share)
                q=r[w]['views'][name]
                np.testing.assert_allclose(q['median'],np.median(a,0),rtol=0,atol=1.e-10)
                partial=a[:,6]
                np.testing.assert_allclose(q['partial'],[partial.min(),np.median(partial),partial.max()],
                                           rtol=0,atol=1.e-10)
                lo,hi=report['envelope']
                require(q['inside']==int(((partial>=lo)&(partial<=hi)).sum()),'Intervals')
    print('All windows agree with direct least squares.')


class TestLinkedMarket(unittest.TestCase):
    def test_common_window(self):
        r=read(lm.OUT)
        check_hashes(r,lm.FILES)
        self.assertEqual(lm.PLAN,r['plan'])
        market=read(lm.mj.OUT)['windows']['matched']['observed']
        self.assertEqual(len(market),48)
        self.assertEqual(r['envelope'],[min(market),max(market)])
        for module,name in [(lm.lr,'fresh'),(lm.pe,'paired')]:
            a=read(module.OUT)
            group=r['groups'][name]
            self.assertLess(group['gap'],1.e-11)
            self.assertEqual(group['complete'],a['complete'])
            self.assertEqual(group['terminal_bad'],sum(a['dated'][str(t)]['bad'] for t in range(20,60)))
            for key,n in [('fixed',32),('rolling',400)]:
                scope=group[key]
                self.assertEqual(scope['n'],n)
                self.assertLessEqual(scope['lower'],scope['vertex']+1.e-12)
                if scope['lower']>max(market)+1.e-9:
                    self.assertEqual(scope['above'],n)
                for measure in lm.PLAN['shares']:
                    v=scope['views'][measure]
                    self.assertEqual(len(v['median']),11)
                    self.assertEqual(v['partial'],sorted(v['partial']))
                    self.assertAlmostEqual(v['partial'][1],v['median'][6])
                    self.assertTrue(0<=v['inside']<=n-scope['above'])


if __name__=='__main__':
    if '--local' in sys.argv:
        local(Path(sys.argv[-1]))
    else:
        unittest.main()
