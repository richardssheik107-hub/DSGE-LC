"""Every archived state and all 16 realized histories count in the extension."""
import gzip
import json
from pathlib import Path
import sys
import unittest
import numpy as np

from scripts.lc_evidence import extension as ex
from scripts.lc_evidence.record import check_hashes,digest,read,require


def verify(v,k):
    check_hashes(v,ex.FILES)
    parent=read((ex.lr if k=='fresh' else ex.pe).OUT)
    require(v['group']==k and v['plan']==ex.PLAN and v['terminal']==parent['terminal'],'Shift')
    require(v['tape']==np.random.default_rng(ex.PLAN['seeds'][k]).integers(16,size=(16,60)).tolist(),
            'Future signs')
    require(v['complete']==sum(a is None and b is None for a,b in zip(
        parent['first'],v['first'],strict=True)),'Complete histories')
    require(list(v['dated'])==list(map(str,range(60,120))),'Horizon')
    for t,a in v['dated'].items():
        require((a['bad']==0)==ex.lr.ea.accepted(a['peak'],a['slack'],a['cash'])
                and v['first'].count(int(t))<=a['bad']<=16 and a['n']==16,'All dates')
    return v


def local(root):
    for k,prefix in [('fresh','连贯'),('paired','配对')]:
        src=root/(prefix+'延伸B')
        report=verify(read(src/'audit.json'),k)
        require(digest(root/(prefix+'B')/'audit.json')==report['parent'],'Input')
        require(report['nodes']==digest(src/'nodes.jsonl.gz'),'Archive')
        first=[None]*16
        with gzip.open(src/'nodes.jsonl.gz','rt',encoding='utf8') as stream:
            for t in range(60,120):
                rows=[]
                for j in range(16):
                    a=json.loads(next(stream))
                    r=a['result']
                    require((a['t'],a['index'])==(t,j) and len(r['x'])==27,'Dates and states')
                    peak=max(map(abs,r['raw'].values()))
                    require(peak==r['peak'] and np.isfinite(peak),'All residuals')
                    if not (peak<=1.e-8 and r['floor']>0. and r['settlement']<=1.e-12):
                        require(r['x']==a['x'],'Failed state')
                        if first[j] is None:
                            first[j]=t
                    rows.append(r)
                require(ex.lr.br.stats(rows)==report['dated'][str(t)],'Metrics')
            require(not stream.read() and first==report['first'],'First failures')
        print(k,report['complete'],first)
        yield k,report


class TestExtension(unittest.TestCase):
    def test_continuation(self):
        both=read(ex.OUT)
        self.assertEqual(set(both),{'fresh','paired'})
        for k in both:
            v=verify(both[k],k)
            self.assertEqual(len(v['first']),16)
            self.assertTrue(all(t is None or 60<=t<120 for t in v['first']))


if __name__=='__main__':
    if '--local' in sys.argv:
        require(dict(local(Path(sys.argv[-1])))==read(ex.OUT),'Portable audit')
    else:
        unittest.main()
