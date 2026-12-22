"""Independent checks of timing, portfolio netting and public summaries."""
from itertools import permutations
import unittest

import numpy as np

from scripts.lc_evidence import position_capacity as s


class Capacity(unittest.TestCase):
    def test_trading_calendar(self):
        row = lambda k:dict(contract='LC'+str(k),open_interest=10)
        a = [row(2412),*[row(2500+i) for i in range(1,12)]]
        self.assertEqual(s.board(a,'2024-12').sum(),110)
        self.assertEqual(s.board(a[1:],'2024-12').sum(),110)
        for z in (a[:-1],a+a[:1],a+[row(2512)]):
            with self.assertRaises(ValueError):
                s.board(z,'2024-12')

    def test_one_side(self):
        x = np.array([[-11,9],[11,-13],[3,7],[0,0],[-3,-5]])
        np.testing.assert_equal(s.depth(x),[11,13,10,0,8])

    def test_permutation(self):
        rng = np.random.default_rng(2345)
        exposure = rng.uniform(.1,2.,size=(4,5))
        cap = rng.uniform(.2,3.,size=5)
        aligned,relaxed = s.limits(exposure,cap)
        extreme = np.max([[min(np.asarray(q)/h) for h in exposure] for q in permutations(cap)],axis=0)
        np.testing.assert_allclose(relaxed,extreme)
        self.assertTrue(np.all(aligned<=relaxed+1.e-14))

    def test_comparison(self):
        x = np.random.default_rng(3).normal(size=(5,69,13))
        v,per = s.signs_only(x,53,68)
        u,w = s.pc.table(x,[53,68])
        for k in v['cor']:
            self.assertAlmostEqual(v['cor'][k],u['cor'][k],places=13)
            np.testing.assert_allclose(per[k],w[k])
        self.assertEqual(v['count'],u['count'])

    def test_public(self):
        v = s.validate(s.read(s.OUT))
        qa = v['qa']
        self.assertEqual((qa['covered'],qa['oi_match'],qa['subsequent'],qa['volume_match']),(27,26,26,23))
        self.assertEqual(qa['mismatch'],['2024-01'])
        self.assertEqual(qa['conflicting'],[])
        self.assertEqual(len(qa['sources']),15)
        self.assertEqual(len(v['ore_anchors']),4)
        self.assertEqual(qa['conflict_detail'][0]['next_prior'],qa['conflict_detail'][0]['oi'])
        for tag,n in zip(s.PLAN['groups'],s.PLAN['sizes'],strict=True):
            self.assertEqual(v['summary'][tag]['extended']['histories'],n*72)

    def test_relaxations(self):
        v = s.read(s.OUT)['summary']
        for k,out in [('matched',[59,85,9,12,2272]),('second',[18,20,6,7,568])]:
            z = v[k]['extended']
            p = z['next']
            self.assertEqual([z['sign_count'],p['aligned'],p['joint'],p['relaxed_joint'],z['strip']['aligned']],out)
        self.assertEqual(v['matched']['short']['next']['joint'],3)
        self.assertEqual(v['second']['short']['next']['joint'],7)


def histories(root):
    """Verify whether the joint design-path counts represent the same innovation histories."""
    v = s.validate(s.read(s.OUT))
    cases = [('三期冻结','same_all_peak_4'),('联合冻结','same_all_peak_4'),('委外冻结','same_all_fixed')]
    paths = s.rows(root/'持仓检验A/histories.csv',v['local_sha256']['histories.csv'])
    tapes = [s.digest(root/folder/name/'tapes.csv') for folder,name in cases]
    s.require(len(set(tapes))==1,'Different tapes')
    for tag,true_paths in [('matched',[14,18,28]),('second',[5,6])]:
        hits = sorted((r['group'],r['name'],int(r['path'])) for r in paths
                      if r['tag']==tag and r['window']=='extended' and r['signs']=='True' and float(r['next'])>=1.)
        expected = sorted((d,k[1],i) for d,k in zip('tjc',cases,strict=True) for i in true_paths)
        s.require(hits==expected,'Design overlap')


if __name__=='__main__':
    import sys
    if sys.argv[1:2]==['--local']:
        histories(s.Path(sys.argv[2]))
    else:
        unittest.main()
