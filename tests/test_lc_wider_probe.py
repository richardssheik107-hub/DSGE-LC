"""No dropping of either successful or unsuccessful states from the old panel."""
import gzip
import json
from pathlib import Path
import sys
import unittest
import numpy as np

from scripts.lc_evidence import wider_probe as wp
from scripts.lc_evidence.record import check_hashes,digest,read,require


def audit(v):
    check_hashes(v,wp.FILES)
    require(v['plan']==wp.PLAN and v['group'] in wp.PLAN['groups'],'Design')
    prior=read(wp.td.OUT)['groups'][v['group']]['periods']
    for key,r in v['periods'].items():
        require(r['n']==prior[key]['n']==16*len(r['dates']) and
                r['original']==prior[key]['bad'],'Prior')
        require(r['revised']==sum(a['bad'] for a in r['dates']) and
                r['revised']==r['original']-r['repaired']+r['lost'],'Paired counts')
        require(0<=r['repaired']<=r['original'] and 0<=r['lost']<=r['n']-r['original'],'Transitions')
        require((r['revised']==0)==wp.lr.ea.accepted(r['peak'],r['slack'],r['cash']),'Gates')
    return v


def local(root):
    for key,label in [('fresh','连贯'),('paired','配对')]:
        out=root/('拓展比较'+key)
        v=audit(read(out/'audit.json'))
        require(v['fit']==digest(root/'远期拓展A/fit.json') and
                v['points']==digest(out/'points.jsonl.gz'),'Policy archive')
        old=[]
        for name in [label+'B',label+'延伸B']:
            folder=root/name
            old.extend(wp.td.rows(folder,read(folder/'audit.json')))
        def bad(r):
            return (max(map(abs,r['raw'].values()))>1.e-8 or
                    r['floor']<=0. or r['settlement']>1.e-12)
        with gzip.open(out/'points.jsonl.gz','rt',encoding='utf8') as stream:
            for first,stop in [(20,60),(60,120)]:
                counts=np.zeros((2,2),dtype=int)
                s=v['periods'][str(first)]
                for t in range(first,stop):
                    row=[]
                    for j in range(16):
                        a=json.loads(next(stream))
                        b=old[(t-20)*16+j]
                        require((a['index'],a['t'])==(j,t)==(b['index'],b['t']) and
                                a['result']['x']==b['result']['x'],'Same state')
                        row.append(a['result'])
                        counts[int(bad(b['result'])),int(bad(row[-1]))]+=1
                    require(wp.lr.br.stats(row)==s['dates'][t-first],'All raw equations')
                require(counts[1,0]==s['repaired'] and counts[0,1]==s['lost'],'Reclassification')
            require(not stream.read(),'Extra rows')
        yield key,v


class TestWider(unittest.TestCase):
    def test_common_support(self):
        obj=read(wp.OUT)
        self.assertEqual(set(obj),{'paired','fresh'})
        self.assertEqual(obj['paired']['fit'],obj['fresh']['fit'])
        for key,g in obj.items():
            a=audit(g)
            self.assertEqual(a['group'],key)
            self.assertEqual(sum(p['n'] for p in a['periods'].values()),1600)
            self.assertEqual(set(a['periods']),{'20','60'})


if __name__=='__main__':
    if '--local' in sys.argv:
        require(dict(local(Path(sys.argv[-1])))==read(wp.OUT),'Public archive')
    else:
        unittest.main()
