import unittest
from scripts.lc_evidence import dispatch_pool as p


class TestUnion(unittest.TestCase):
    def test_status(self):
        def row(a,b):
            return dict(dist={'all':[a,b]})
        out=row(.011,.02)
        ok=row(.009,.01)
        maybe=row(.009,.012)
        self.assertEqual(p.union([out,ok],'all',.01),0)
        self.assertEqual(p.union([out,maybe],'all',.01),2)
        self.assertEqual(p.union([out,out],'all',.01),1)
        with self.assertRaises(ValueError):
            p.union([ok,row(.02,.01)],'all',.01)

    def test_cannot_mix_coordinates(self):
        matrices=[]
        for j in [0,1]:
            x=[0.]*4
            x[j]=.2
            bounds={k:[max(x[i] for i in axes)]*2 for k,axes in p.hull.GROUPS.items()}
            matrices.append({'d':{'free':dict(dist=bounds,marginal=x)}})
        out=p.summarize(matrices,['d'],'free',.01)
        self.assertEqual(out['joint']['all'],[0,1,0])
        self.assertEqual(out['always_outside'],[0]*4)
        self.assertEqual(out['all_marginals_in_one_spec_but_joint_out'],0)
        self.assertEqual(out['joint']['qif'],[1,0,0])

    def test_roster_duplicate(self):
        one=dict(day='d',pair=0,audit='sha')
        with self.assertRaises(ValueError):
            p.roster(dict(lanes=[dict(pairs=[one,one])]))
