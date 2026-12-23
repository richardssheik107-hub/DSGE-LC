"""Verify the solver signature, the expanded tree and the archived diagnostics."""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np

from scripts.lc_evidence import extension_read as er
from scripts.lc_evidence.record import digest, read, require


def local(session):
    check = er.collect(session/'延长审计A')
    require(check==er.validate(read(er.OUT)),'Archive')
    for label,job in check['records'].items():
        folder = session/'延长A'/label
        require(job['source']==digest(folder/'solve.json') and
                job['controls']==digest(folder/'receding.npz') and
                job['notice']==digest(session/('预告A_'+label)/'tree.npz') and
                job['dated']==digest(session/('求解A_'+job['role'])/'policy.npz'),'Parent controls')
        for case,group in job['cases'].items():
            data = read(session/'延长审计A'/label/(case+'.json'))
            for key,size in er.audit.COUNTS.items():
                records = data['raw'][key]
                require(len(records)==size and max(max(map(abs,z['raw'].values())) for z in records)==
                        group[key]['peak'] and min(z['floor'] for z in records)==group[key]['slack']
                        and max(z['settlement'] for z in records)==group[key]['settlement'],'Ledgers')
                for name,series in data['decisions'].get(key,{}).items():
                    require(abs(np.mean(series)-group[key]['mean'][name])<1.e-13,'Levels')
        print(label,'ok')


class Tests(unittest.TestCase):
    def test_recalculation(self):
        items = er.validate(read(er.OUT))['records']
        self.assertEqual(len(items),4)
        for rec in items.values():
            for case,g in rec['cases'].items():
                self.assertTrue(g['passed'])
                first,last = rec['trace'][case][0],rec['trace'][case][-1]
                if case=='hard25':
                    self.assertGreater(first['raw'][1],1.e-8)
                    self.assertEqual(g['t0']['on_shift'],1)
                self.assertLess(max(last['raw']),5.e-12)
                self.assertEqual(g['t1']['on_rush'],0 if case=='both_known' else 16)
                self.assertLess(g['peak'],1.e-8)

    def test_control_indices(self):
        for depth in (1,2,3):
            ids = er.audit.groups(depth)
            self.assertEqual(len(ids),16**depth)
            self.assertTrue(np.all(np.bincount(ids)==2**depth))
            for j,ix in enumerate(ids):
                expected = sum(((j//(16**k))%16//2)*8**k for k in range(depth))
                self.assertEqual(ix,expected)

    def test_mutation(self):
        v = read(er.OUT)
        for field in ['peak','passed','critical']:
            bad = copy.deepcopy(v)
            bad['records']['reference_0']['cases']['hard25']['t1'][field] = -1
            with self.assertRaises(ValueError):
                er.validate(bad)


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--local':
        local(Path(sys.argv[2]))
    else:
        unittest.main()
