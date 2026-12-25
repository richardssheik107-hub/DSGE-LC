"""Check the term decomposition without requiring redistribution of settlement data."""
from pathlib import Path
import json
import sys
import unittest

import numpy as np

from scripts.lc_evidence import live_curve as x
from scripts.lc_evidence.record import digest, mapped, months, read, require, rows


class CurveChecks(unittest.TestCase):
    def test_certificate(self):
        v = x.validate(read(x.OUT))
        self.assertEqual([r['count'] for r in v['stress']],[40,880,40,1040])
        for r in v['tenth']:
            self.assertEqual(r['other']['spot_delivery_open']['n'],0)
            self.assertIsNone(r['other']['spot_delivery_open']['rho'])
            self.assertEqual(r['main'],r['other']['spot_active'])

    def test_exact_split(self):
        rng = np.random.default_rng(123)
        t,h,g,a,b = rng.normal(size=(5,36))
        data = np.column_stack((t,g+h,h,g,a,b))
        vals = x.covariances(data,np.empty((36,0)))
        np.testing.assert_allclose(vals[:5],np.corrcoef(data.T)[0,1:])
        self.assertAlmostEqual(vals[5]+vals[6],vals[0])
        self.assertAlmostEqual(vals[5],np.cov(data.T)[0,2]/np.std(t,ddof=1)/np.std(g+h,ddof=1))
        with self.assertRaises(ValueError):
            x.covariances(data,np.ones((36,1)))

    def test_matched(self):
        a = dict(rank=10,month='2024-12',code2='LC2502',day='',close1=2.,close2=3.)
        b = dict(rank=10,month='2025-01',code1='LC2502',day='',close1=4.,cpi='')
        row, = x.links([a,b],'close')
        self.assertEqual(row['real'],'')
        self.assertAlmostEqual(row['fixed'],np.log(4/3))
        with self.assertRaises(ValueError):
            x.links([a,dict(b,code1='LC2503')],'close')

    def test_reject(self):
        v = read(x.OUT)
        v['tenth'][0]['main']['loading'] += .005
        with self.assertRaises(ValueError):
            x.validate(v)


def independent(group,design):
    name = design['use']
    r = design['quote']
    p = design['spot']
    driver = design['driver']
    z = []
    for k in range(1,int(design['months'])):
        if int(design['drop']) in (k-1,k):
            continue
        a,b = group[k-1:k+1]
        if name.startswith('delivery') and (not b['close0'] or
            (name.endswith('open') and b['interest0']=='0') or
            (name.endswith('range') and any(b[t]=='0' for t in ('in_range0','in_range1')))):
            continue
        if name=='range' and any(b[t]=='0' for t in ('in_range1','in_range2')):
            continue
        if name=='active' and any(b['vol'+str(i)]=='0' for i in range(1,5)):
            continue
        def grow(field):
            return np.log(float(b[field])/float(a[field]))
        def spread(f,g):
            return np.log(float(b[f])/float(b[g]))
        term = spread(r+'1',r+'0') if name.startswith('delivery') else spread(r+'2',r+'1')
        B = spread(r+'1',p)
        z.append([grow(r+'1' if driver=='future' else p)-grow('cpi'),grow('q'),grow('mysteel'),
                  B,term,B-term,spread(r+'3',r+'2'),spread(r+'4',r+'3')])
    require(len(z)==int(design['n']),'Unbridged observations')
    if len(z)<8:
        require(all(not design[k] for k in x.KEYS),'Sparse secondary comparison')
        return
    w = np.asarray(z)
    X = np.ones((len(w),1)) if driver=='plain' else np.column_stack((np.ones(len(w)),w[:,:2]))
    Q,_ = np.linalg.qr(X)
    v = w[:,2:]-Q@(Q.T@w[:,2:])
    c = np.cov(v.T)
    targets = np.r_[np.corrcoef(v.T)[0,1:],c[0,2:4]/np.sqrt(c[0,0]*c[1,1]),
                    c[1,2]/c[1,1],np.sqrt([c[1,1],c[2,2]])]
    np.testing.assert_allclose(targets,[float(design[k]) for k in x.KEYS],atol=1.e-10,rtol=0)


def replay(folder,out):
    from tests.test_lc_emp_steel_timing import reconstruct
    doc = x.validate(read(x.OUT))
    require(read(out/'audit.json')==doc,'Same basis certificate')
    data = {f:rows(out/f,g) for f,g in doc['local_sha256'].items()}
    prices,days = reconstruct(folder)
    one = folder/'后段核对来源A/sina2701.txt'
    require(digest(one)==read(x.src.src.ev.REG)['sources']['sina2701']['sha256'],'Deferred contract')
    text = one.read_text(encoding='utf-8')
    prices['LC2701'] = mapped(json.JSONDecoder().raw_decode(text[text.index('[{'):])[0],'d')
    clocks = mapped(rows(folder/'市场A/clocks.csv'),'day')
    wind = mapped(rows(folder/'216时点C/same_date.csv'),'day')
    panel = data['strip.csv']
    for r in panel:
        i = int(r['rank'])
        t = r['month']
        d = [k for k in days if k.startswith(t)][i-1]
        require(d==r['day'],'Clock')
        if d[:7]<='2026-06':
            require(all(float(r[k])==float(clocks[d][k]) for k in ('spot','q','mysteel','cpi'))
                    and float(r['wind'])==float(wind[d]['wind']),'Physical data')
        for j in (range(5) if t<='2026-06' else (1,2)):
            code = 'LC'+str(np.datetime64(t,'M')+j).replace('-','')[2:]
            k = str(j)
            require(r['code'+k]==code,'Delivery code')
            raw = prices[code].get(d)
            if not raw:
                require(j==0 and not r['close0'],'Absent expiry')
            else:
                require(all(float(raw[key])==float(r[u+k]) for key,u in
                          zip('csvp',('close','settle','vol','interest'))),'Bar')
                require(int(r['in_range'+k])==int(float(raw['l'])<=float(raw['s'])<=float(raw['h'])),
                        'Settlement qualification')
    groups = {j:[r for r in panel if r['rank']==str(j)] for j in range(1,11)}
    for row in data['windows.csv']:
        independent(groups[int(row['rank'])],row)
    for r in data['matched.csv']:
        k = r['contract']
        f = 'c' if r['quote']=='close' else 's'
        a,b = r['day'],r['next_day']
        diff = np.log(float(prices[k][b][f]))-np.log(float(prices[k][a][f]))
        require(abs(diff-float(r['fixed']))<=1.e-12,'Same contract repricing')
        if r['real']:
            diff -= np.log(float(clocks[b]['cpi'])/float(clocks[a]['cpi']))
            require(abs(diff-float(r['real']))<=1.e-12,'Real calendar')
    print('Rechecked 37 contract files, 310 clocks, 600 matched changes and 2128 designs')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        replay(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
