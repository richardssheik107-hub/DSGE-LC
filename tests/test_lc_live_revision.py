"""Independent propagation, chronology and failed panel accounting."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from scripts.lc_evidence import live_revision as r


class CarryRevisions(unittest.TestCase):
    def test_queue(self):
        a = r.innovations(['000','444','241','117'],np.array([.4,.2]))
        np.testing.assert_allclose(a,[[-.4,-.2],[.4,-.2],[0.,-.2],[-.2,.2]])

    def test_counts(self):
        p = np.array([.125,.375,.5])
        for u in [0.,.9,.125,.5]:
            for n in [4,8,16]:
                c = r.frequencies(p,n,u)
                d = r.parent.systematic(['0','1','2'],p,n,u)
                self.assertEqual(c.tolist(),[d.get(str(i),0) for i in range(3)])

    def test_score(self):
        y = np.ones((14,4))
        memo = {(i,s):np.full(4,j*.1) for i in range(3,17) for j,s in enumerate(r.STAGES)}
        e = r.evaluate(memo,y)
        r.agree(e['change'],np.full((4,4),.1))
        r.agree(e['total_change'],np.full(4,.3))
        r.agree(e['joint'],[1.,.9,.8,.7,.6])

    def test_chronology(self):
        # Exercise the actual #419 loop, replacing only economic trees and scoring.
        def propagate(t,cloud,count,n):
            k = len(next(iter(count)))
            keys = ['0'*k+s for s in '04']
            w = np.array([.5,.5])
            a = np.arange(10.).reshape(2,5)+cloud['stored']
            return keys,w,a,3*a,np.array([[-1.,-1.],[1.,1.]])

        def route(t,base,cloud,selected,*args):
            return {'stored':sum(int(k[-1])*n for k,n in selected.items())},[]

        def run(panel):
            t = SimpleNamespace(center=np.zeros(27),origin='frozen')
            with patch.object(r.parent,'propagate',side_effect=lambda *a:
                              propagate(a[0],dict(stored=a[1].get('stored',0)),*a[2:])), \
                 patch.object(r.parent,'route',side_effect=route), \
                 patch.object(r.parent,'summary',side_effect=lambda p,d:(d,[])), \
                 patch('builtins.print'):
                rep,path,_,_ = r.parent.one(t,None,panel,np.ones(2),None,None,0,0,False,{})
            return rep['scores'],path

        original = [dict(material_622=-1.,composite=-1.) for _ in range(17)]
        baseline,paths = run(original)
        for j in range(1,17):
            other = original[:j]+[dict(material_622=1.,composite=1.) for _ in range(17-j)]
            data,changed = run(other)
            for (method,i),v in baseline.items():
                h = dict(lag1=1,lag2=2,same=0)[method]
                if i-h<j:
                    np.testing.assert_array_equal(data[method,i],v)
            self.assertEqual([a for a in paths if a['step']<j],
                             [a for a in changed if a['step']<j])
            if j>=3:
                self.assertFalse(np.array_equal(data['same',j],baseline['same',j]))

    def test_complete_archive(self):
        obj = r.validate(r.read(r.OUT))
        altered = deepcopy(obj)
        altered['cases'][1]['trials'][0]['matched'] -= 1
        with self.assertRaises(ValueError):
            r.validate(altered)
