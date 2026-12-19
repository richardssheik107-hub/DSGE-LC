import unittest
from collections import Counter
from itertools import product

import numpy as np
from scripts.lc_evidence import region_audit as au, region_states as st


class TestFrozenMatrix(unittest.TestCase):
    def test_precommitted(self):
        counts=Counter()
        sizes=Counter()
        for k,g,s,tapes in au.rp.benchmark():
            counts[k]+=len(tapes)
            sizes[k]+=tapes.size
            self.assertLess(tapes.max(),16)
            self.assertGreaterEqual(tapes.min(),0)
        self.assertEqual(sum(counts.values()),3312)
        self.assertEqual(counts['random'],2048)
        self.assertEqual(counts['fresh'],512)
        self.assertEqual(set(sizes)-set(au.NAMES),set())
        for k in sizes:
            self.assertEqual(au.NAMES[k],sizes[k])
        self.assertEqual(sum(au.NAMES.values()),253593)

    def test_signs(self):
        seq=[]
        parts=list(au.rp.paired())
        for k,g,s,paths in parts:
            x=paths.reshape(8,16,69)
            self.assertTrue((x[:,:,0]==np.arange(16)).all())
            self.assertTrue((x[:,0:1,1:]==x[:,:,1:]).all())
            seq.extend(row.tobytes() for row in x[:,0,1:])
        self.assertEqual(len(set(seq)),2048)
        self.assertEqual(sum(r[3].size for r in parts),2260992)
        self.assertTrue(set(au.PLAN['new_iid']['seeds']).isdisjoint(au.PLAN['mechanism']['seeds']))
        self.assertEqual(set(map(tuple,st.PLAN['states'])),set(product([-1,1],[-1,1],[1],[-1])))
        count=0
        for name,g,s,t in st.jobs():
            self.assertTrue(np.array_equal(t,parts[g][3][:,:42]))
            count+=t.size
        self.assertEqual(count,430080)

    def test_synthetic_gate(self):
        a=np.ones((2,len(au.rp.FIELDS)))
        d=au.table(a)
        for k in ('raw_max','settlement','domain','I','independent'):
            d[k][:]=0
        d['raw_max'][1]=au.PLAN['raw']
        self.assertEqual(au.rp.describe(a)['failed'],0)
        d['raw_max'][1]+=1.e-14
        with self.assertRaises(ValueError):
            au.rp.describe(a)
        d['accepted'][1]=0
        self.assertEqual(au.rp.describe(a)['failed'],1)
        d['capacity'][0]=0
        d['accepted'][0]=0
        self.assertEqual(au.rp.describe(a)['failed'],2)

    def test_schema(self):
        self.assertEqual(len(au.rp.FIELDS),len(set(au.rp.FIELDS)))
        self.assertEqual(au.rp.FIELDS[-17:],au.STATES)
        self.assertEqual(au.PLAN['raw'],1.e-8)
        self.assertEqual(au.PLAN['settlement'],1.e-12)
        self.assertEqual(au.PLAN['record_count'],431)
        self.assertEqual(au.PLAN['scales'],[.01]*4)
