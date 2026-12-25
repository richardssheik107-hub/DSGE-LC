"""Public coverage and independent private checks for #353. No policy training."""
from copy import deepcopy
from itertools import product
from math import fsum
from pathlib import Path
import sys
import unittest

import numpy as np

from scripts.lc_evidence import emp_wealth_check_report as r
from scripts.lc_evidence.record import digest, read, require, rows

w = r.w
HELD = [104,108,109,110,118]
CONTROL = [20,42,64,86]


class Wealth(unittest.TestCase):
    def test_coverage(self):
        v = r.validate(read(r.OUT))
        self.assertEqual(w.DATES,HELD+CONTROL)
        self.assertEqual(len(w.COMMON),11)
        self.assertEqual(len(w.EXTRA),16)
        self.assertEqual(sum(a['branches'] for a in v['results'].values()),55296)
        self.assertEqual(sum(a['archived'] for a in v['results'].values()),3840)
        self.assertEqual(sorted(sum(r.G.values(),[])),list(range(27)))

    def test_locality(self):
        x = np.arange(54.).reshape(2,27)
        target = x+1.
        original = x.copy()
        for key,idx in [('wealth',[11,12,13]), ('stock',[18]), ('wealth_stock',[11,12,13,18]),
                        ('WI',[11,12]), ('memory',[0,1,2,3,23,24])]:
            expected = np.zeros_like(x)
            expected[:,idx] = 1.
            np.testing.assert_array_equal(w.hybrid(x,target,key)-x,expected)
        np.testing.assert_array_equal(w.hybrid(x,target,'wealth25')[:,11:14], x[:,11:14]+.25)
        np.testing.assert_array_equal(w.hybrid(x,target,'restart'),target)
        np.testing.assert_array_equal(x,original)

    def test_reject_changes(self):
        cert = read(r.OUT)
        for key,value in [('branches',27647),('error',1.e-8),('outside_I',1.e-6),
                          ('tail',[104]),('failed',0)]:
            bad = deepcopy(cert)
            bad['results']['paired'][key] = value
            with self.assertRaises(ValueError):
                r.validate(bad)
        cert['results']['replay']['interaction'][0]['exact'] += 1.e-5
        with self.assertRaises(ValueError):
            r.validate(cert)

    def test_coverage_of_failed_rows(self):
        for k,v in read(r.OUT)['results'].items():
            n = 5 if k=='paired' else 4
            focus = v['contrasts']['focus']
            self.assertEqual(focus['original']['failures'],n)
            self.assertEqual(focus['wealth']['failures'],0)
            self.assertEqual(sum(abs(u['I'])>1.e-8 for u in v['focus']),n)
            self.assertEqual(sum(a['outside_F'] for a in v['interaction'][:5]),30)

    def test_cash_identity(self):
        x = np.zeros((16,120,27))
        x[:,:,11:14] = np.array([-.05,-.1,-.05])
        x[:,:,14:16] = np.array([.2,-.2])
        levels = np.full((16,120),.5)
        data = dict(state=x,bond_price=np.full_like(levels,.99),spot=levels,
                    consumption=np.full((16,120,4),.002))
        accounts = r.cash(data,.99)
        item = accounts['accounts'][0]
        np.testing.assert_allclose(item['settlement'],[0.,10.4,-10.4,0.])
        np.testing.assert_allclose(item['remainder'],[0.,-10.4,10.4,0.],atol=1.e-13)
        data['consumption'][3,9,3] += 1.e-5
        with self.assertRaises(ValueError):
            r.cash(data,.99)

    def test_euler_formula(self):
        x = np.ones((12,16,4))
        a = dict(consumption=x,next_consumption=np.repeat(x[:,:,None,:],16,axis=2),
                 price=np.ones((12,16))*.98,bonds=np.zeros((12,16,4)),
                 raw=np.zeros((12,16,560)),red=np.zeros((12,16,26)),labels=r.FOCS,
                 y=np.zeros((12,16,16,27)),peak=np.zeros((12,16)),floor=np.ones((12,16)),
                 settlement=np.zeros((12,16)),passed=np.ones((12,16),bool))
        meta = dict(weights=[1/16]*16,beta=.98,gamma=[1,2,2,2])
        r.repeated(a,meta,a['raw'][0])
        a['next_consumption'][-1,-1,15,1] += 1.e-4
        with self.assertRaises(ValueError):
            r.repeated(a,meta,a['raw'][0])


def archive(root, design, cert):
    times = []
    for j in range(0,120,12):
        with np.load(root/f'histories/rock/{design}/t{j}.npz',allow_pickle=False) as z:
            times.append({k:z[k] for k in ('sign','state','peak','passed','raw','spot','bond_price')})
    a = {k:np.vstack([c[k] for c in times]) for k in times[0]}
    np.testing.assert_array_equal(a['peak'],abs(a['raw']).max(2))
    orig = a['state']
    b = (orig[:,:,11:14]-orig[0,0,11:14])/[.020,.016,.016]
    rank = np.sum(b*b,axis=2).ravel().argsort()[::-1]
    first = [divmod(int(i),16) for i in rank[:16]]
    require(first[0]==(111,2) and sorted(first)==[(j,2) for j in range(104,120)],
            'Fixed late history, not all in error')
    np.testing.assert_array_equal(np.argwhere(~a['passed']),[(t,2) for t in
                                  (HELD if design=='paired' else HELD[:-1])])
    require(cert['rank_max_failure']==max(j+1 for j,(t,k) in enumerate(first)
                                         if not a['passed'][t,k]),'Descending ranks')
    # Separate sums for producer I. Reconstruct yesterday's position and
    # the settlement reference from the state, not from the reported components.
    price = a['bond_price'][:,2]
    B = orig[:,2,12]
    delta = (a['spot'][:,2]-orig[:,2,16])*orig[:,2,14]
    for rec in cert['cash']['accounts']:
        j = rec['t']
        charge = fsum((1-price[t])*B[t+1]-.01*B[0] for t in range(j))
        settlement = fsum(delta[:j])
        np.testing.assert_allclose([B[j]-B[0],charge,settlement],
                                   [rec[k][1] for k in ('net','discount','settlement')],
                                   atol=1.e-13,rtol=0.)
    return a


def local(parent,enlarged,out,dest):
    cert = r.validate(read(r.OUT))
    require(cert==read(dest/'audit.json'),'Same published results')
    cases = rows(dest/'probes.csv',cert['local_sha256']['probes.csv'])
    originals = rows(dest/'path_states.csv',cert['local_sha256']['path_states.csv'])
    index = {(a['design'],int(a['path']),int(a['t']),a['mode']):a for a in cases}
    require(len(index)==len(cases)==3456 and len(originals)==3840,'Complete record')
    discrepancy = 0.
    for k,v in cert['results'].items():
        history = archive(parent if k=='paired' else enlarged,k,v)
        file = out/k/'audit.json'
        require(digest(file)==v['signature'],'Local archive')
        meta = read(file)
        beta = meta['meta']['beta']
        require(meta['meta']['gamma']==[1.,2.,2.,2.],'Consumption exponents')
        for t,s in zip(HELD+CONTROL,meta['hashes'],strict=True):
            path = out/k/f't{t}.npz'
            require(digest(path)==s,'Unchanged probes')
            with np.load(path,allow_pickle=False) as b:
                d = dict(b)
            y = d['y']
            np.testing.assert_array_equal(d['x'][0],history['state'][t])
            np.testing.assert_allclose(d['raw'][0],history['raw'][t],atol=1.e-13,rtol=0.)
            np.testing.assert_allclose(y[0,np.arange(16),history['sign'][t+1]],
                                       history['state'][t+1],atol=1.e-13,rtol=0.)
            slopes = history['state'][0,:,:4]
            repeated = y[:,:,:,:4] - slopes
            require(abs(repeated-repeated[:,:,:1]).max()<1.e-13 and len(np.unique(slopes,axis=0))==16,
                    'All signed shocks once each')
            np.testing.assert_allclose(d['raw'][10],history['raw'][0,history['sign'][t]],
                                       atol=1.e-13,rtol=0.)
            idx = list(d['labels']).index('E35.bond_euler_WID[1]')
            for m,j in product(range(12),range(16)):
                i,key = ((j,list(w.COMMON)[m]) if m<11 else (2,list(w.EXTRA)[j]))
                row = index.pop((k,i,t,key))
                x = history['state'][t,i].copy()
                a = history['state'][0,history['sign'][t,i]]
                for name,p in (w.COMMON|w.EXTRA)[key].items():
                    ix = (r.G|dict(W=[11],I=[12],D=[13]))[name]
                    x[ix] += p*(a[ix]-x[ix])
                require(abs(x-d['x'][m,j]).max()<1.e-14,'Fixed intervention')
                ratio = d['consumption'][m,j,1]/d['next_consumption'][m,j,:,1]
                res = d['price'][m,j]-fsum(float(c)**2*beta/16 for c in ratio)
                discrepancy = max(discrepancy,abs(res-d['raw'][m,j,idx]),abs(res-float(row['euler'])))
                require(abs(d['raw'][m,j]).max()==float(row['peak']) and
                        int(row['passed'])==d['passed'][m,j], 'Raw peak')
            for j in range(11):
                require(np.all(abs(y[j,:,:,18]-y[j,:,:1,18])<1.e-13), 'Inventory before next shocks')
    require(not index and discrepancy<1.e-13,'Direct 16-branch Euler check')
    print('3840 archive records, 3456 probes, 55296 branches, max direct Euler gap',discrepancy)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
