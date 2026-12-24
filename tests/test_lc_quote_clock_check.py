"""Independent recomputation from signed LC prices, dates, and physical session counts."""
from copy import deepcopy
import json
from pathlib import Path
import re
import sys
import unittest

import numpy as np

from scripts.lc_evidence import quote_clock_check as cc
from scripts.lc_evidence.record import read,require,rows,months


class Clock(unittest.TestCase):
    def test_calendar(self):
        v = cc.validate(read(cc.OUT))
        for a in v['quotes'].values():
            self.assertEqual([x['n'] for x in a['hold']['tri']],[2]*3)
            self.assertTrue(all('rho' not in x for x in a['hold']['tri']))
            self.assertEqual(a['late']['expiry']['n'],8)
            self.assertEqual(a['late']['drop_month']['n'],10)
            self.assertEqual(a['late']['drop_pair']['n'],9)
        for edit in [lambda x:x['coverage']['rank_4'].update(missing=['2025-12']),
                     lambda x:x['quotes']['close']['hold']['covariance'].update(change=-18.),
                     lambda x:x['supplement']['close']['events']['late'].update(n=8)]:
            t = deepcopy(v)
            edit(t)
            self.assertRaises(ValueError,cc.validate,t)

    def test_covariance(self):
        rng = np.random.default_rng(241)
        def sample():
            s,p,f = rng.normal(size=(3,8))
            return np.stack([s-p,f-s,s,s,p,f])
        a,b = sample(),sample()
        u = cc.contrast(a,b)
        target = 1.e4*(np.cov(b[0],b[1])[0,1]-np.cov(a[0],a[1])[0,1])
        self.assertAlmostEqual(sum(u[k] for k in cc.PARTS),target,places=9)
        b[0,0] += .01
        self.assertRaises(AssertionError,cc.contrast,a,b)

    def test_too_short(self):
        self.assertEqual(cc.summary(np.zeros((6,2))),dict(n=2))
        self.assertEqual(cc.summary(np.zeros((6,0))),dict(n=0))


def near(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2.e-10)


def corr(x,y):
    return np.corrcoef(x,y)[0,1]


def statistics(z,r):
    require(r['n']==len(z),'Observation count')
    if len(z)<3:
        require(r==dict(n=len(z)),'Suppressed insufficient records')
        return
    x,b,h = z.T[:3]
    design = np.column_stack([x,np.ones(len(x))])
    weights = np.linalg.lstsq(design,z[:,1:3],rcond=None)[0][0]
    near([corr(x,b),corr(x,h),*weights],[r[k] for k in ('rho','same_rho','beta','same_beta')])


def local(base,book,folder):
    v = cc.validate(read(folder/'audit.json'))
    require(v==read(cc.OUT),'Archive')
    cal,spot,cpi,codes,prices = cc.q.inputs(base,book)
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    _,days,last = cc.q.lo.sources(home)
    path = home/'补采_期货/sina_lc2607.txt'
    for bar in json.loads(re.search(r'=\((\[.*\])\);',path.read_text(encoding='utf8'),re.S)[1]):
        if bar['d'] in ('2026-06-15','2026-06-16'):
            prices[('LC2607',bar['d'])] = bar
    raw = rows(folder/'links.csv',v['local_sha256']['links.csv'])
    key = lambda r:(r['quote'],r['kind'],int(r['key']),r['month'])
    saved = {key(r):r for r in raw}
    require(len(saved)==len(raw),'Repeated links')
    panels = {}
    for (quote,kind,j,t),r in saved.items():
        f = 'c' if quote=='close' else 's'
        prev = str(np.datetime64(t,'M')-1)
        code = 'LC'+str(np.datetime64(t,'M')+(2 if kind=='far' else 1))[2:].replace('-','')
        a,b = r['previous'],r['current']
        require(code==r['contract'] and prev==a[:7] and t==b[:7] and b<='2026-06-12','Same delivery')
        for month,d in ((prev,a),(t,b)):
            if kind in ('fixed','archive'):
                require(days.index(last[codes[month]])-days.index(d)==j,'Remaining sessions')
            else:
                require(cal[month].index(d)+1==j,'Rank')
        f0,f1 = (float(prices[(code,d)][f]) for d in (a,b))
        near([float(r[k]) for k in ('spot','old_spot','future','old_future','inflation')],
             [np.log(spot[b]),np.log(spot[a]),np.log(f1),np.log(f0),np.log(cpi[t]/cpi[prev])])
        x = np.log((spot[b]/cpi[t])/(spot[a]/cpi[prev]))
        y = np.log((f1/cpi[t])/(f0/cpi[prev]))
        panels.setdefault((quote,kind,j),{})[t] = [x,np.log(f1/spot[b]),y,np.log(spot[b]),np.log(spot[a]),np.log(f1)]
    for quote,cases in v['quotes'].items():
        col = 'c' if quote=='close' else 's'
        for name,r in cases.items():
            dates = months(*cc.WINS[name])
            def matrix(k,j,subset=dates):
                source = panels[quote,k,j]
                return np.array([source[t] for t in subset if t in source])
            for j in range(1,16):
                statistics(matrix('rank',j),r['daily'][str(j)])
            full = [t for t in dates if all(t in panels[quote,'rank',k] for k in range(1,16))]
            for j in range(1,16):
                statistics(matrix('rank',j,full),r['extended'][j-1])
            for j in range(2,11):
                x = matrix('rank',j)
                prev = matrix('rank',j-1)
                for tag,a,b in [('same',x,x),('lag_spot',x,prev),('lag_future',prev,x),('lag_both',prev,prev)]:
                    near(corr(x[:,0],a[:,5]-b[:,3]),r['timing'][tag][j-2])
            for data in (r['first_means'],r['extended_means']):
                for i,value in enumerate(data):
                    mat = [matrix('rank',k,full if len(data)==3 else dates) for k in range(5*i+1,5*i+6)]
                    statistics(np.mean(mat,axis=0),value)
            for j,rec in zip((5,10,15),r['tri'],strict=True):
                statistics(matrix('rank',j,full),rec)
            for j,tenor in zip((5,10),r['tenor'],strict=True):
                both = [t for t in dates if all(t in panels[quote,'far',g] for g in (5,10))]
                left,right = matrix('rank',j,both),matrix('far',j,both)
                statistics(left,tenor['near'])
                statistics(right,tenor['far'])
                near(corr(left[:,0],left[:,5]-right[:,5]),tenor['curve_rho'])
            for kind,block in [('fixed',r['fixed']),('archive',v['supplement'][quote]['fixed'][name])]:
                both = [t for t in dates if all(t in panels[quote,kind,g] for g in (16,20,24))]
                for j in (16,20,24):
                    statistics(matrix(kind,j),block[str(j)]['available'])
                    statistics(matrix(kind,j,both),block[str(j)]['common'])
            a,b = matrix('rank',5),matrix('rank',10)
            covariance = lambda x,y:1.e4*np.cov(x,y)[0,1]
            ds,do,df = (b-a).T[3:]
            result = r['covariance']
            expected = [np.mean([covariance(ds,z[:,1]) for z in (a,b)]),
                        -np.mean([covariance(do,z[:,1]) for z in (a,b)]),
                        np.mean([covariance(z[:,0],df) for z in (a,b)]),
                        -np.mean([covariance(z[:,0],ds) for z in (a,b)])]
            near(expected,[result[k] for k in cc.PARTS])
            near(corr(ds,df),result['within_rho'])
            for label in ('pair','month'):
                month = label=='month'
                support = np.arange(len(dates))
                outcomes = []
                shifts = {5:[],10:[]}
                for j in range(len(dates)+int(month)):
                    ix = (support!=j)&((support+1!=j) if month else True)
                    if ix.sum()<3:
                        continue
                    outcomes.append([corr(x[ix,0],x[ix,1]) for x in (a,b)])
                    for t,x in ((5,a),(10,b)):
                        prev = matrix('rank',t-1)
                        shifts[t].append([corr(x[ix,0],w[ix]) for w in
                                          (prev[:,5]-x[:,3],x[:,1],x[:,5]-prev[:,5])])
                near(np.min(outcomes,axis=0),r['drop_'+label]['minimum'][:2])
                near(np.max(outcomes,axis=0),r['drop_'+label]['maximum'][:2])
                for t in (5,10):
                    item = r['lag_checks'][str(t)][label]
                    near(np.min(shifts[t],axis=0),item['minimum'])
                    near(np.max(shifts[t],axis=0),item['maximum'])
            for archived,event in [(False,r['expiry']),(True,v['supplement'][quote]['events'][name])]:
                used = [t for t in dates if archived or t<'2026-06']
                x = matrix('rank',10,used)[:,0]
                for mode in ('event','calendar'):
                    vals = []
                    for t in used:
                        code = 'LC'+t[2:].replace('-','')
                        day = last[code] if mode=='event' else cal[t][9]
                        d = days.index(day)
                        vector = [float(prices[codes[t],k][col]) for k in days[d-3:d+3]]
                        vals.append(np.diff(np.log(vector)))
                    require(len(vals)==event['n'],'Event count')
                    near([corr(x,y) for y in np.array(vals).T],event[mode])
    print(f'Checked {len(raw)} links and both calendars, daily clocks, averages, leave-outs, maturities and expiry windows.')


if __name__=='__main__':
    if sys.argv[1:2]==['--local']:
        local(*map(Path,sys.argv[2:]))
    else:
        unittest.main()
