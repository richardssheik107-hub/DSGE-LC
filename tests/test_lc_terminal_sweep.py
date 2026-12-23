"""Reconcile the fourth layer with the earlier eight probes and the private ledgers."""
import copy
import sys
import unittest
from pathlib import Path

import numpy as np

from scripts.lc_evidence import terminal_sweep as sweep
from scripts.lc_evidence.record import read, require


def local(folder):
    v = sweep.validate(read(sweep.OUT))
    require(sweep.collect(folder)==v,'Source and node checks')
    for label,rec in v['results'].items():
        for case,z in rec['cases'].items():
            rows = read(folder/label/(case+'.json'))
            for i,row in enumerate(rows):
                require(row['at']==i and row['valid']==sweep.ea.accepted(
                    row['peak'],row['floor'],row['settlement']) and
                    row['raw'][row['binding']]==row['signed'],'Unscaled conditions')
            require(abs(np.mean([r['premium'] for r in rows])-z['premium'])<1.e-15,'Premium')
            print(label,case,len(rows),len(z['failed']))


class Tests(unittest.TestCase):
    def test_complete_histories(self):
        v = sweep.validate(read(sweep.OUT))
        cells = [s for job in v['results'].values() for s in job['cases'].values()]
        self.assertEqual(sum(q['n'] for q in cells),49152)
        self.assertTrue(all(not q['failed'] for q in cells))
        missed = v['results']['alternative_14']['cases']['both_known']
        self.assertNotIn(missed['critical'],sweep.PLAN['probes'])
        self.assertGreater(missed['peak'],missed['probes'])

    def test_coverage_and_gates(self):
        v = read(sweep.OUT)
        for k,z in [('n',4095),('failed',[3]),('slack',0.),('cash',2.e-12),('probes',0.)]:
            bad = copy.deepcopy(v)
            bad['results']['reference_0']['cases']['hard25'][k] = z
            with self.assertRaises(ValueError):
                sweep.validate(bad)


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--local':
        local(Path(sys.argv[2]))
    else:
        unittest.main()
