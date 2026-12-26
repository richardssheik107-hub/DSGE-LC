import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace as S

import numpy as np

from scripts.lc_evidence import delivery_informed as s, delivery_informed_report as out


class Plan(unittest.TestCase):
    def test_distinct_openings(self):
        data = {str(k):dict(first='x',dates=[str(k)],cover=2.,ratio=1.05) for k in range(21)}
        data['4']['dates'].append('21')
        info = {k:dict(first='x',dates=v['dates'].copy(),amount=2.,where='book') for k,v in data.items()}
        with patch.object(s.b,'DATES',list(map(str,range(22)))):
            s.calendar(info,data)
            data['1']['first'] = info['1']['first'] = '1'
            with self.assertRaises(ValueError):
                s.calendar(info,data)

    def test_one_coordinate(self):
        x = np.ones(27)
        y = x.copy()
        y[17] = 1.15
        with patch.object(s.a,'root',return_value=x),patch.object(s.verify,'root',return_value=y):
            z = s.root(S(m=S(c0=S(q=1.))),dict(cover=.6,sign=1,ratio=1.15))
            np.testing.assert_array_equal(z,y)

    def steps(self,flags):
        seen = []
        def load(t,p,key,recheck):
            seen.append((key['attempt'],key['ratio'],key['previous']))
            ok = flags[len(seen)-1]
            return dict(passed=ok,artifact='tmp',key=key),([1],[2]) if ok else None
        news = {'m':dict(cover=1.,ratio=1.25)}
        with patch.object(s.h,'seed',return_value=([1],[2],'base')), patch.object(s,'load',side_effect=load), \
                patch.object(s,'digest',return_value='receipt'):
            row,tree = s.process(S(),None,news,news,{0:None},{},Path('private'),'m',0,'read')
            self.assertEqual(row['passed'],tree is not None)
            return row,seen

    def test_keep_failure(self):
        for f in ((False,False),(False,True,False)):
            row,seen = self.steps(f)
            self.assertFalse(row['passed'])
            self.assertEqual(len(row['events']),len(f))
            self.assertNotEqual(row['selected'],'half')
        row,seen = self.steps((False,True,True))
        self.assertEqual(seen,[('direct',1.25,'base'),('half',1.125,'base'),('retry',1.25,'tmp')])
        self.assertEqual(row['selected'],'retry')

    def test_portable(self):
        row = dict(audit=dict(candidates=168,accepted=167,intermediate=2,retries=1,branches=167*18720,
                              max_raw=1.e-10,max_scaled=1.e-10,max_initial=0.,max_plan_inherited=0.),
                   market=dict(common_months=20))
        p = dict(id=547,sha256_lf={},vintage={},groups={f'i{i}_{m}':row for i,m in s.h.r.keys()})
        with patch.object(out,'check_hashes'):
            out.portable(p)
            row['audit']['branches'] += 1
            with self.assertRaises(ValueError):
                out.portable(p)
            row['audit']['branches'] -= 1
            row['market']['ledger'] = [1,2]
            with self.assertRaises(ValueError):
                out.portable(p)
