from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import tail_diagnosis as td
from scripts.lc_evidence.record import check_hashes, digest, read, require


class TestCoverage(unittest.TestCase):
    def test_all_failures(self):
        v=read(td.OUT)
        check_hashes(v,td.FILES)
        self.assertEqual(v['plan'],td.PLAN)
        for name,n,high in [('paired',33,536),('fresh',80,601)]:
            old,new=v['groups'][name]['periods'].values()
            self.assertEqual((old['bad'],old['n']),(0,640))
            self.assertEqual((new['n'],new['bad']),(960,n))
            self.assertEqual((new['both'][2],new['flagged'][2]),(n,high))
            self.assertEqual(new['causes']['bonds'],n)
            self.assertEqual(new['causes']['futures'],0)
            self.assertLess(new['both'][1],n)
            self.assertTrue(new['both'][0]<=new['both'][1]<=new['bad'])
            self.assertEqual(len(new['failed_axes']),23)


def local(root):
    data=read(td.OUT)
    path=root/'远期核对B'
    require(data==read(path/'audit.json'),'Record')
    src=root/'远期A'
    c,P,_=td.lr.tr.extra(src)
    with np.load(src/'train.npz') as d:
        X=td.lr.st.pr.basis((d['X']-c)@P)
    R=np.linalg.qr(X,mode='r')
    for key,v in data['groups'].items():
        archive=path/f'{key}.npz'
        require(v['archive']==digest(archive),'Inputs')
        with np.load(archive) as d:
            z,h,limits,failed=[d[k] for k in ('z','h','limits','fail')]
            V=td.lr.st.pr.basis((z-c)@P)
            pred=(np.linalg.solve(R.T,V.T)**2).sum(0)
            np.testing.assert_allclose(h,pred,rtol=1.e-8,atol=1.e-10)
            outside=(z<limits[0])|(z>limits[1])
            flags=np.column_stack((outside[:,11:13].any(1),outside.any(1),pred>v['reference']))
            np.testing.assert_array_equal(flags,d['flags'])
            for name,slice_ in [('20',slice(640)),('60',slice(640,None))]:
                u=v['periods'][name]
                require(flags[slice_].sum(0).tolist()==u['flagged'] and
                        flags[slice_][failed[slice_]].sum(0).tolist()==u['both'],'Archive counts')
    print('QR and SVD agree on all 3,200 states.')


if __name__=='__main__':
    if '--local' in sys.argv:
        local(Path(sys.argv[-1]))
    else:
        unittest.main()
