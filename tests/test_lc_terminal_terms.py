"""Check the fixed-path accounting and retain the failed boundary decisions."""
import sys
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import terminal_terms as tt
from scripts.lc_evidence.record import digest,read,require
from tests.test_lc_high_read import near


class TerminalTerms(unittest.TestCase):
    def test_swap_and_interaction(self):
        x,y,z,w = (np.full((2,5),v) for v in (2.,3.,5.,11.))
        a,b = tt.split(x,y,z,w),tt.split(x,z,y,w)
        near(a[:,1],b[:,2])
        near(a[:,2],b[:,1])
        near(a[:,0],2.)
        near(a[:,1],3.5)
        near(a[:,2],5.5)
        near(a[:,3],a[:,1]+a[:,2])
        near(a[:,0]+a[:,3],w)

    def test_agreement(self):
        v = tt.validate(read(tt.OUT))
        for key,mod,n in [('D',tt.rr,288),('E',tt.fr,128)]:
            s = v['stats'][key]
            self.assertEqual(s['n'],n)
            self.assertEqual(s['final_over'][1:],[n]*4)
            self.assertGreater(s['raw_over'][4],0)
            jobs = read(mod.OUT)['jobs']
            for f,j in [('E35',slice(0,4)),('stock_interior',slice(4,5))]:
                target = max(a['terminal_probe']['components'][f]
                             for job in jobs.values() for a in job['results'].values())
                near(max(s['peak'][4][j]),target,1.e-12)
            for raw,adj,total in zip(s['rms'][0],s['rms'][3],s['rms'][4],strict=True):
                self.assertLessEqual(abs(raw-adj),total+1.e-15)
                self.assertLessEqual(total,raw+adj+1.e-15)


def local(path):
    v = tt.validate(read(tt.OUT))
    require(read(path/'audit.json')==v,'Replicate headers')
    for key,s in v['stats'].items():
        values = []
        for tag,row in v['records'].items():
            if tag.startswith(key+'_'):
                p = path/(tag+'.json')
                require(row['sha256']==digest(p),'Ledger changed')
                d = read(p)
                require(d['paths']==tt.rr.hr.indices(3),'All fixed terminal states')
                values.extend(d['parts'])
        cube = np.array(values)
        require(cube.shape==(s['n'],5,5),'Shape')
        near(cube[:,0]+cube[:,1]+cube[:,2],cube[:,4],1.e-14)
        near(np.linalg.norm(cube,axis=0)/np.sqrt(len(values)),s['rms'],1.e-14)
        near(abs(cube).max(0),s['peak'])
        near((abs(cube[:,3])>abs(cube[:,0])).sum(0),s['change_larger'])
        print(key,len(values),'checked')


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--local':
        local(Path(sys.argv[2]))
    else:
        unittest.main()
