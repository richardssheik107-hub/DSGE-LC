"""Independent OLS, lag availability and beginning-of-month physical identities."""
from datetime import date
from pathlib import Path
import gzip
import json
import sys
import unittest

import numpy as np

from scripts.lc_evidence import quote_inventory as qi
from scripts.lc_evidence.record import digest, intake, read, require, rows


def ols(y, stock):
    y = np.asarray(y)
    if y.ndim == 1:
        y = y[:, None]
    simple = np.corrcoef(np.column_stack([y[:, :3], stock]), rowvar=False)[3:,:3]
    target = np.column_stack([y[:,2],stock])
    partial = []
    for j,k in ((3,4), (5,4), (0,1)):
        design = np.column_stack((np.ones(len(y)), y[:, j], y[:, k]))
        z = target-design @ np.linalg.lstsq(design,target,rcond=None)[0]
        partial.append(np.corrcoef(z,rowvar=False)[0,1:])
    return np.column_stack([simple,*partial])


class TestInventoryTiming(unittest.TestCase):
    def test_ols(self):
        rng = np.random.default_rng(710)
        x = rng.normal(size=(5,14,6))
        y = rng.normal(size=(5,14,4))
        out = qi.scores(x,y)
        np.testing.assert_allclose(out,[ols(a,b) for a,b in zip(x,y)],atol=2.e-12)
        keep=[1,3,*range(5,14)]
        np.testing.assert_allclose(qi.scores(x[:,keep],y[:,keep]),
                                   [ols(a[keep],b[keep]) for a,b in zip(x,y)],atol=2.e-12)
        before = out[:,:,3].copy()
        x[:,:,:2] += rng.normal(size=(5,14,2))
        np.testing.assert_allclose(qi.scores(x,y)[:,:,3],before,atol=1.e-12)
        y[:,:,0] = 0.
        with self.assertRaises(ValueError):
            qi.scores(x,y)

    def test_order(self):
        labels = ['2025-01-15','2025-01-16','2025-01-17','2025-01-23']
        self.assertEqual(qi.quote_tag(labels,'2025-01-23',1),'2025-01-17')
        self.assertEqual(qi.quote_tag(labels,'2025-01-23',7),'2025-01-16')
        with self.assertRaises(ValueError):
            qi.quote_tag(labels,'2025-01-15',1)
        a = np.arange(16*98*3).reshape(16,98,3)
        r = qi.windows(a)
        self.assertEqual(r.shape,(1360,14,3))
        np.testing.assert_array_equal(r[84],a[0,-14:])
        np.testing.assert_array_equal(r[85],a[1,:14])
        np.testing.assert_array_equal(r[-1],a[-1,-14:])

    def test_portable(self):
        v = qi.validate(read(qi.OUT))
        self.assertEqual(v['observed']['Mysteel/10']['dates'][0],3)
        self.assertEqual(v['observed']['Mysteel/end']['dates'][0],0)
        self.assertEqual(v['common']['positions'],[1,3,*range(5,14)])
        self.assertEqual(len(v['plan']['dates']),14)
        for name,n in [('early',96),('late',144),('rolling',4080)]:
            self.assertEqual(sum(g[name]['n'] for g in v['groups'].values()),n)
        self.assertEqual(sum(g['rolling']['flags']['direct'] for g in v['groups'].values()),15)
        # Aggregated order statistics must use the two series on the very same path.
        for group in v['groups'].values():
            for sub in qi.ORIGINS:
                for k,d in enumerate(group[sub]['order'].values()):
                    lo, hi = group[sub]['minimum'],group[sub]['maximum']
                    self.assertGreaterEqual(d['minimum'],lo[0][k]-hi[1][k]-1.e-12)
                    self.assertLessEqual(d['maximum'],hi[0][k]-lo[1][k]+1.e-12)


def local(base,root,out):
    v = qi.validate(read(out/'audit.json'))
    require(v==read(qi.OUT),'Different public result')
    raw = rows(out/'observations.csv',v['local_sha256']['observations.csv'])
    weekly = intake(base/'第一阶段_产业依据与方程检验/研究复核','lc_inventory.csv')
    table = {date.fromisoformat(r['date']):float(r['smelter_t']) for r in weekly}
    require(len(raw)==56,'Incomplete market panel')
    empirical, restricted = [], []
    keep=[1,3,*range(5,14)]
    stamps={m:d['seen_label'] for m,d in read(qi.rg.pc.REF)['monthly'].items()}
    for label,record in v['observed'].items():
        block = [r for r in raw if r['label']==label]
        require([r['month'] for r in block] == qi.PLAN['dates'],'Observation order')
        for j,r in enumerate(block):
            month=np.datetime64(r['month'],'M')
            stamp=max(stamps[str(month-1)],stamps[str(month-2)])
            late=stamp>=r['quote']+' 15:00'
            require(r['prior_release']==stamp and r['current_release']==stamps[str(month)]
                    and r['previous_q_release'][:10]<r['quote'] and r['late']==str(late)
                    and r['common']==str(j in keep) and late==(label.endswith('/10') and j not in keep),
                    'Incorrect stock, output or quote date')
            if j>0:
                np.testing.assert_allclose(float(r['previous']),float(block[j-1]['current']),atol=1.e-12)
            if label.startswith('SMM'):
                for k,days,col in [('tag',1,'prior_tag'),('buffer',7,'buffer_tag')]:
                    d = date.fromisoformat(r['quote'])
                    latest = max(z for z in table if (d-z).days>=days)
                    require(latest.isoformat()==r[k],'No same-day label allowed')
                    prior = date.fromisoformat(r[k+'_start'])
                    if j:
                        require(prior.isoformat()==block[j-1][k],'Nonadjacent stock labels')
                    np.testing.assert_allclose(float(r[col]), np.log(table[latest])-np.log(table[prior]),
                                               atol=1.e-12,rtol=0.)
        val = np.array([[float(r[k]) for k in ('p','q','b','old_p','flash','nominal_p')] for r in block])
        stocks = np.array([[float(r[k]) for k in record['values']] for r in block])
        direct = ols(val,stocks)
        np.testing.assert_allclose(direct,list(record['values'].values()),atol=1.e-11,rtol=0.)
        empirical.append(direct[:3])
        matched=ols(val[keep],stocks[keep])
        np.testing.assert_allclose(matched,list(record['common_values'].values()),atol=1.e-11,rtol=0.)
        restricted.append(matched[:3])
    empirical = np.array(empirical)
    restricted = np.array(restricted)
    archive = rows(out/'windows.csv',v['local_sha256']['windows.csv'])
    grid = {(r['group'],int(r['path']),int(r['start'])):r for r in archive}
    require(len(archive)==len(grid)==4080,'Path identities')
    for key,summary in v['groups'].items():
        file=root/('宽域检查'+key)/'nodes.jsonl.gz'
        require(digest(file)==read(qi.rg.lr.OUT)[key]['nodes'],'Archive digest')
        with gzip.open(file,'rt',encoding='utf8') as stream:
            saved={(r['index'],r['t']):r['result'] for line in stream
                   if (r:=json.loads(line))['tag']=='paths'}
        # Infer closing stock independently from the next contract balance, where available.
        values,common=[],[]
        for j in range(16):
            a=[]
            for t in range(20,120):
                r=saved[j,t]
                u=r['current']
                if t<119:
                    closing=u['inv']+.125*saved[j,t+1]['x'][19]/.99
                else:
                    phys=u['q']-2.97*r['x'][18]-4*r['current_gap']
                    closing=(u['inv']+phys)*.5
                a.append([u['spot'],u['q'],closing,u['forward']])
            p,q,s,f=np.log(a).T
            dp,dq,di=np.diff(p),np.diff(q),np.diff(s)
            x=np.column_stack([dp[1:],dq[1:],(f-p)[2:],dp[:-1],dq[:-1],dp[1:]])
            y=np.column_stack([di[1:],di[:-1],s[1:-1]])
            path,subpath=[],[]
            for start in range(85):
                direct=ols(x[start:start+14],y[start:start+14])
                rr=grid[key,j,start+20]
                data=[[float(rr[t+'_'+k]) for k in qi.METRICS] for t in qi.STOCK]
                np.testing.assert_allclose(data,direct,atol=3.e-10,rtol=0.)
                path.append(direct)
                subpath.append(ols(x[start:start+14][keep],y[start:start+14][keep]))
            values.append(path)
            common.append(subpath)
        for category, origins in qi.ORIGINS.items():
            reconcile(values,empirical,origins,summary[category])
            reconcile(common,restricted,origins,summary['common'][category])
    print('Checked 4 survey calendars and all 4080 simulated windows with independent OLS.')


def reconcile(values,empirical,origins,info):
    sample = np.array(values)[:,np.array(origins)-20].reshape(-1,3,6)
    np.testing.assert_allclose(np.median(sample,axis=0),info['median'],atol=3.e-10,rtol=0.)
    for rule,ids in qi.JOINT.items():
        count=info['counts'][rule]
        match=np.ones(sample.shape[:2],bool)
        for k in ids:
            lo=np.min(empirical[:,:,k],axis=0)
            hi=np.max(empirical[:,:,k],axis=0)
            match &= (sample[:,:,k]>=lo) & (sample[:,:,k]<=hi)
        require([count[u] for u in qi.STOCK]==match.sum(0).tolist()
                and count['both']==(match[:,0]&match[:,1]).sum(),'Timing and quantity masks')
    for j,name in enumerate(qi.METRICS):
        delta = sample[:,0,j]-sample[:,1,j]
        d=info['order'][name]
        np.testing.assert_allclose([d[k] for k in ('minimum','median','maximum')],
                                   np.percentile(delta,[0,50,100]),atol=3.e-10,rtol=0.)
        observed=empirical[:,0,j]-empirical[:,1,j]
        require(d['negative']==(delta<0).sum() and
                d['inside']==((delta>=observed.min()) & (delta<=observed.max())).sum(),'Pairing mismatch')


if __name__=='__main__':
    if len(sys.argv)==5 and sys.argv[1]=='--local':
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
