"""Independent common-share cover and multiplier checks."""
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import shared_clock as s
from scripts.lc_evidence.record import read,require,rows
from tests import test_lc_market_shares as prior


def cover(cells):
    # Expand each address to the finest row/column interval. A parent and a child cannot both count.
    bits = np.zeros((2048,2048),dtype=bool)
    for d,i,j in cells:
        require(0<=d<=11 and 0<=i<2**d and 0<=j<2**d,'Partition level')
        side = 2**(11-d)
        block = bits[i*side:(i+1)*side,j*side:(j+1)*side]
        require(not block.any(),'Overlapping regions')
        block[:] = True
    require(bits.all(),'Incomplete exclusions')


def local(base,night,out):
    v = s.validate(read(s.OUT))
    require(v==read(out/'audit.json'),'Frozen result')
    g = prior.empirical(base,night)
    clean = np.concatenate([g[:12*23],g[14*23:]])
    w = []
    panel = read(prior.mo.mc.rj.OUT)['cases']
    observed = read(prior.mo.rm.OUT)['market']['relaxed']
    for r in v['records']:
        matches = [a for a in panel if all(a[k]==r[k] for k in ('s','label','design'))]
        require(len(matches)==1,'Matched inventory rule')
        z,_ = prior.histories.archive(night/'交互A',matches[0])
        t,j = r['start'],r['path']
        w.append(prior.from_archive(z,t,j))
        idx = np.arange(t,t+22)
        levels = np.log(np.stack([z[k][idx,j] for k in ['spot','q','forward']]))
        sd = np.std(np.vstack([np.diff(levels[:2],axis=1),levels[2,1:]-levels[0,1:]]),axis=1,ddof=1)
        prior.close(r['sd'],sd)
        for key,name in [('lower','low'),('upper','high')]:
            prior.close(sd*r[key],np.array(observed[name])[[7,8,10]])
    file = rows(out/'cells.csv',v['local_sha256']['cells.csv'])
    for key,r in v['checks'].items():
        x = clean if key.endswith('_clean') else g
        if key in ('first_clean','long_clean'):
            win = w[int(key=='long_clean')]
            prior.close(win.exact(np.array(r['shares'])),r['values'][0])
            weights = np.zeros(len(x))
            for k,mass in r['certificates'][0]['weights']:
                weights[k] = mass
            require(min(weights)>=0 and abs(weights.sum()-1.)<1.e-9,'Convex mixture')
            prior.close(weights@x,r['values'][0])
            continue
        a = [z for z in file if z['key']==key]
        require(len(a)==r['leaves'],'Every exclusion')
        cover([tuple(int(z[k]) for k in ['d','i','j']) for z in a])
        for k,win in enumerate(w):
            b = [z for z in a if int(z['which'])==k]
            if not b:
                continue
            d,i,j = np.array([[int(z[f]) for f in ('d','i','j')] for z in b]).T
            corners = (np.stack([i,j],1)[:,None,:]+prior.CORNERS)/2.**d[:,None,None]
            limits = win.enclose(corners)
            v0 = np.array([[float(z['v'+str(n)]) for n in range(4)] for z in b])
            prior.close(np.abs(v0).sum(1),1.)
            diff = np.min(limits*v0[:,:,None],2).sum(1)-(x@v0.T).max(0)
            require(diff.min()>1.e-8,'Every cell excludes at least one window')
            prior.close(diff,[float(z['gap']) for z in b],1.e-9)
        prior.close(min(float(z['gap']) for z in a),r['smallest'])
    print('Paired coverage verified for 644 and 598 targets. Both individual witnesses and scale gaps checked.')


class CommonReport(unittest.TestCase):
    def test_complete_partition(self):
        cover([(1,0,0),(1,0,1),(1,1,0),(1,1,1)])
        with self.assertRaises(ValueError):
            cover([(1,0,0),(2,0,0)])
        with self.assertRaises(ValueError):
            cover([(1,0,0)])

    def test_published(self):
        v = s.validate(read(s.OUT))
        self.assertEqual([a['status'] for a in v['checks'].values()],
                         ['excluded','inside','inside','excluded'])
        self.assertTrue(all(c['interval'][0]>c['interval'][1] for c in v['records']))
        self.assertEqual(sum(q['inside'] for q in read(s.ms.OUT)['reports']),2)
        for key in ['paired','paired_clean']:
            v['checks'][key]['unknown'] = .1
            with self.assertRaises(ValueError):
                s.validate(v)
            v['checks'][key]['unknown'] = 0.


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
