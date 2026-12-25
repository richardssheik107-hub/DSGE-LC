"""Recheck measurement masks, all frozen paths and LP decisions by independent geometry."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial import ConvexHull

from scripts.lc_evidence import emp_market_replay as rp, emp_market_support as support
from scripts.lc_evidence.record import close, digest, months, read, require, rows


class Replay(unittest.TestCase):
    def test_no_forward_or_negative_index(self):
        t = months('2024-05','2026-02')
        opened = months('2024-03','2025-12')
        offered = months('2024-04','2026-01')
        offered[1] = offered[0]  # Stale report until next month.
        table = [dict(month=a,open_month=b,pre_day_month=c) for a,b,c in zip(t,opened,offered)]
        left,right = rp.mapping(table)
        self.assertEqual(left[2,0],0)
        self.assertEqual(left[4,0],right[4,0])
        self.assertEqual(right[4,1]-left[4,1],2)
        table[1]['open_month'] = opened[0]
        with self.assertRaises(ValueError):
            rp.mapping(table)
        table[1].update(open_month=opened[1],pre_day_month=t[1])
        with self.assertRaises(ValueError):
            rp.mapping(table)

    def test_dated_replay(self):
        v = rp.validate(read(rp.OUT))
        self.assertEqual(sum(v['bad']),0)
        self.assertEqual(v['summary'][0]['main_inside'],[21,2030,2759,2116,1254])
        self.assertEqual(np.prod(v['shape']),887040)
        for item in v['summary']:
            self.assertEqual(item['ranks_joint'][9],0)

    def test_joint_relaxation(self):
        rec = support.validate(read(support.OUT))
        self.assertEqual(len(rec['checks']),48)
        primary = {r['name']:r for r in rec['checks'] if r['weight']==.5 and r['rank']==10}
        self.assertEqual([primary[k]['pooled'] for k in ('dated','lagged','all')],[44,19,0])
        self.assertEqual([primary[k]['close'] for k in ('dated','lagged','all')],[15,6,0])
        self.assertTrue(all(r['single']==0 for r in rec['checks']))

    def test_projection_agrees_with_direct_fit(self):
        g = np.random.default_rng(321)
        y = np.exp(g.normal(size=(3,2,22)))
        stocks = np.exp(g.normal(size=(3,2,24)))
        left = np.broadcast_to(np.arange(2,23),(14,5,21))
        z = rp.replay(*y,stocks,np.stack([left,left+1]))
        for j in range(2):
            controls = np.column_stack([np.ones(21),np.diff(np.log(y[:2,j]),axis=1).T])
            a = np.log(y[2,j,1:]/y[0,j,1:])
            b = np.diff(np.log(stocks[:,j,2:]),axis=1)
            matrix = np.vstack([a,b]).T
            r = matrix-controls@np.linalg.lstsq(controls,matrix,rcond=None)[0]
            expected = np.corrcoef(r.T)[1:,0]
            np.testing.assert_allclose(z[:,j],np.broadcast_to(expected[:,None,None],z[:,j].shape),
                                       atol=1.e-12,rtol=0.)


def calendar(folder,rec):
    table = rows(folder/'clocks.csv',rec['market']['clocks.csv'])
    dates = months('2024-03','2026-02')
    result = np.zeros((2,14,5,21),dtype=int)
    for rank in range(1,15):
        v = [r for r in table if r['block']=='prior' and int(r['rank'])==rank]
        for k in range(21):
            row,prior = v[k+1],v[k]
            x = dates.index(row['month'])
            h = dates.index(row['open_month'])
            t = dates.index(row['pre_day_month'])
            q = dates.index(prior['pre_day_month'])
            result[0,rank-1,:,k] = [x-1,x-2,h-1,t-1,q]
            result[1,rank-1,:,k] = [x,x-1,h,t,t]
    return result


def raw(base,group,label,mask):
    day = base/'供给扩张_20261225'
    vals,flags = [],[]
    for design in ('first','long'):
        _,z,_ = rp.sm.t.frozen(base/'改期与市场_20261225/交互A',day/'整程A',day/'重解A',
                               group,label,design)
        stocks = np.stack([z['inv']+z['earmarked'],z['inv'],z['inv']+z['earmarked']+z['client']])
        for s in range(20,87 if design=='first' else 197,22):
            front = stocks[:,:,s-2:s+22]
            num,den = front[:,:,mask[1]],front[:,:,mask[0]]
            growth = np.log(num/den).transpose(1,4,0,2,3).reshape(len(z['q']),21,-1)
            changes = [np.log(z[key][:,s+1:s+22]/z[key][:,s:s+21]) for key in ('spot','q')]
            basis = (np.log(z['forward'][:,s+1:s+22])-np.log(z['spot'][:,s+1:s+22]))[:,:,None]
            x = np.stack([np.ones_like(changes[0]),*changes],axis=2)
            all_y = np.concatenate((growth,basis),axis=2)
            resid = all_y-x@(np.linalg.pinv(x)@all_y)
            u = resid/np.linalg.norm(resid,axis=1,keepdims=True)
            c = (u[:,:,-1:] * u[:,:,:-1]).sum(1)
            vals.append(c.reshape(len(z['q']),3,14,5).transpose(1,0,2,3))
            flags.append(~z['passed'][:,s-2:s+22].all(1))
    return np.concatenate(vals,axis=1),np.concatenate(flags)


def in_hull(source,target):
    # A separating facet beyond the stated max-norm guard certifies exclusion.
    if not len(target):
        return np.array([],dtype=bool)
    h = ConvexHull(source).equations
    d = (target@h[:,:-1].T+h[:,-1])/np.abs(h[:,:-1]).sum(1)
    peak = d.max(axis=1)
    require(np.all((peak<=1.e-12)|(peak>support.TOL)), 'Check near-facet case independently')
    return peak<=1.e-12


def geometry(market,models,archive,cert):
    grid = support.grid(market)
    entries = rows(archive/'distances.csv',cert['local_sha256']['distances.csv'])
    keyed = {(r['name'],int(r['rank']),float(r['weight']),int(r['policy']),int(r['window'])):r
             for r in entries}
    require(len(entries)==len(keyed),'Unique candidate')
    for r in cert['checks']:
        w = rp.WEIGHTS.index(r['weight'])
        rank = r['rank']-1
        start = {'all':0,'lagged':1,'dated':2}[r['name']]
        g = grid[rank,:,:,start:]
        x = models[:,w,:,rank,start:]
        inside = np.logical_and(x>=g.min((0,1)),x<=g.max((0,1))).all(2)
        a = x[inside]
        pooled = g.reshape(-1,x.shape[2])
        tests = [in_hull(p,a) for p in (pooled,g[0],g[1])]
        require([len(a),*[int(k.sum()) for k in tests]]==
                [r[k] for k in ('box','pooled','close','settle')],'Convex support')
        for j,(p,k) in enumerate(zip(*np.nonzero(inside),strict=True)):
            key = (r['name'],r['rank'],r['weight'],p,k)
            row = keyed.pop(key)
            close(float(row['nearest']),float(np.max(abs(pooled-a[j]),axis=1).min()),1.e-12)
            require((float(row['distance'])<=support.TOL)==tests[0][j],'Combined distance')
            for col,res in zip(('close','settle'),tests[1:]):
                require((bool(row[col]) and float(row[col])<=support.TOL)==res[j], 'Single quotation')
    require(not keyed,'Complete LP audit')
    print('Verified',len(entries),'box hits across 48 comparisons by hull facets.')


def local(base,market,model,archive):
    cert = rp.validate(read(rp.OUT))
    lp = support.validate(read(support.OUT))
    require(read(model/'audit.json')==cert and read(archive/'audit.json')==lp,'Archives')
    for file,h in cert['local_sha256'].items():
        require(digest(model/file)==h,'Signed replay')
    mask = calendar(market,cert)
    with np.load(model/'replay.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(mask,f['calendar'])
        result,failed,limits = f['correlation'],f['failed'],f['limits']
    np.testing.assert_array_equal(limits,cert['limits'])
    for j,(g,l) in enumerate(cert['policies']):
        c,bad = raw(base,g,l,mask)
        np.testing.assert_array_equal(bad,failed[j])
        np.testing.assert_allclose(c,result[j],rtol=0.,atol=1.e-10)
    table = rows(model/'comparisons.csv')
    require(len(table)==2520,'12 x 3 x 14 x 5')
    for z in table:
        t = int(z['rank'])-1
        w = rp.WEIGHTS.index(float(z['weight']))
        g = cert['policies'].index([z['group'],z['label']])
        j = rp.VIEWS.index(z['view'])
        x = result[g,w,:,t]
        hit = (x<=limits[t,:,1])&(x>=limits[t,:,0])
        close(float(z['median']),float(np.median(x[:,j])),1.e-12)
        require(int(z['inside'])==hit[:,j].sum() and int(z['joint'])==hit.all(1).sum(),
                'Per-policy windows')
    print('Recomputed',result.size,'correlations from frozen physical records.')
    geometry(market,result,archive,lp)


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
