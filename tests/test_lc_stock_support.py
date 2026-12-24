"""Recreate the opening-stress leverage measure with QR and direct triangular solves."""
from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.linalg import solve_triangular

from scripts.lc_evidence import stock_support as ss
from scripts.lc_evidence.record import read,digest,require


def compare(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-9,rtol=1.e-7,equal_nan=False)


def local(base,old,root,source,out):
    v = ss.validate(read(ss.OUT))
    require(v==read(out/'audit.json'),'Local record')
    original = read(ss.inh.OUT)
    for report,inp in zip(v['cases'],original['cases'],strict=True):
        s,l = report['s'],report['label']
        f = f's{s}_{l}'
        folder = root/'ratio'/f
        require(digest(folder/'training.npz')==report['training'] and
                digest(folder/'rule.npz')==report['projection'],'R6 signature')
        model,_,_ = ss.rp.load(base,old,root,s,l)
        coords = ss.rp.jp.ja.engine(s,l).KEEP
        with np.load(folder/'training.npz') as b,np.load(folder/'rule.npz') as m:
            train = b['now'][8*64:]
            proj = m['proj']
        Q,R = np.linalg.qr(ss.rp.gp.basis(train@proj))
        top = (Q**2).sum(1).max()
        compare(top,report['ref'])
        data = {}
        names = []
        for t in (21,30,37,46,61,70,77,86,93,102):
            path = source/f/f't{t}.npz'
            require(digest(path)==inp['audit']['dates'][str(t)]['file'],'Stress grid identity')
            with np.load(path,allow_pickle=False) as z:
                a = z['state'].reshape(-1,27)
                prices = z['spot'].ravel()
                raw = z['raw'].reshape(2048,-1)
                names = list(z['columns'])
            x = a-model.base
            cap = a[:,6]+np.sum(a[:,9:11]*model.p.ramp_weights,axis=1)
            x[:,6] = (1.-model.k0/cap)*model.k0
            for j in (0,1):
                x[:,12+j] += (prices-a[:,16])*a[:,14+j]-(prices-model.base[16])*model.base[14+j]
            x = (x/model.widths)[:,coords]
            exceed = (x<train.min(0))|(x>train.max(0))
            B = ss.rp.gp.basis(x@proj)
            score = solve_triangular(R.T,B.T,lower=True)
            h = np.square(score).sum(0)/top
            fail = abs(raw)>1.e-8
            tags = [names.index(k) for k in names if k.startswith('E35.bond_euler_')]
            require(len(tags)==4,'Bond columns')
            for j,size in enumerate([.005,.01]):
                for flag in (False,True):
                    take = (fail.any(1)==flag)&(np.arange(2048)//1024==j)
                    if not take.any():
                        continue
                    stats,levels,counts = data.setdefault((size,flag),(Counter(),[],Counter()))
                    levels.extend(h[take].tolist())
                    mask = exceed[take]
                    stats.update(dict(n=int(take.sum()),above=int((h[take]>1).sum()),
                                      wealth=int(mask[:,10:13].any(1).sum()),
                                      bonds=int(fail[take][:,tags].any(1).sum()),
                                      marginal_stock=int(mask[:,14].sum()),any_raw=int(mask.any(1).sum()),
                                      other=int(mask[:,[*range(10),13,*range(15,23)]].any(1).sum())))
                    for k,bad in enumerate(fail[take].sum(0)):
                        if bad:
                            counts[names[k]] += int(bad)
        for row in report['stats']:
            stats,levels,counts = data.pop((row['size'],row['failed']))
            require(dict(counts)==row['equations'] and all(row[k]==z for k,z in stats.items()),
                    'Every equation and all masks')
            compare(np.quantile(levels,[0.,.5,1.]),row['leverage'])
        require(not data,'Missing stratum')
        print(s,l,'20480 projections and original equation failures verified',flush=True)


class Coverage(unittest.TestCase):
    def test_certificate(self):
        v = ss.validate(read(ss.OUT))
        groups = [r for a in v['cases'] for r in a['stats']]
        self.assertEqual(sum(g['n'] for g in groups),122880)
        self.assertEqual(sum(g['n'] for g in groups if g['failed']),1396)
        self.assertFalse(any(g['failed'] and g['size']==.005 for g in groups))
        v['cases'][0]['training'] = '0'*64
        with self.assertRaises(ValueError):
            ss.validate(v)

    def test_simultaneous_failures(self):
        names = ['E35.bond_euler_'+k for k in ('WID[0]','WID[1]','WID[2]','F')]+['raw_reduced']
        a = np.zeros((2,5))
        a[0,[1,3,4]] = [2.e-8,-3.e-8,3.e-8]
        a[1,4] = 2.e-8
        u = ss.summarize(np.array([.5,2.]),np.zeros((2,23),bool),np.ones(2,bool),abs(a),names)
        self.assertEqual((u['bonds'],u['above'],u['equations']['raw_reduced']),(1,1,2))


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
