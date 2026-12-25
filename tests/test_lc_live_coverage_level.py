"""#467. Portable algebra, plus a local check bypassing allocation and weighting helpers."""
import argparse
from itertools import product
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_coverage_level as main
from scripts.lc_evidence.record import (ROOT,VERIFY,digest,read,require,rows,mapped,months,intake)


class TestCoverage(unittest.TestCase):
    def test_two_conventions(self):
        weight = np.array([[.5,.5],[.9,.1]])
        q = np.array([1.,3.])
        own,client = np.array([1.,.3]),np.array([.2,.6])
        a = main.ratios(weight,q,own,client)
        # Equal masses cancel in the ratio of sums, but only after both sums are formed.
        np.testing.assert_allclose(a[0],[.55,.75,1.3/4.,2.1/4.,2.,2.1/2.])
        self.assertGreater(a[0,1],a[0,3])
        for rate in (0.,.5,1.):
            expected = weight@((own+rate*client)/q)
            np.testing.assert_allclose(expected,(1-rate)*a[:,0]+rate*a[:,1])
        a = main.ratios(weight,q,np.array([.1,2.]),client)
        self.assertLess(a[0,1],a[0,3])

    def test_optimistic_bounds(self):
        x = np.array([.15,.05,.6])
        y = np.array([.25,.10,.7])
        out = main.distances(x,y,.15,.40)
        self.assertEqual((out['below'],out['above']),(1,1))
        self.assertAlmostEqual(out['floor'],np.hypot(.05,.2)/np.sqrt(3.))
        self.assertAlmostEqual(out['shortage'],.2/3.)

    def test_common_vs_pointwise(self):
        zero,one = np.array([.12,.12]),np.array([.22,.22])
        left,right = np.array([.12,.20]),np.array([.14,.22])
        self.assertFalse(main.shared(left,right,zero,one))
        self.assertEqual(main.distances(left,right,zero,one)['floor'],0.)
        self.assertTrue(main.shared(left,right+.1,zero,one))
        self.assertFalse(main.shared(left,right,one,one))

    def test_no_empty_amounts(self):
        with self.assertRaises(ValueError):
            main.ratios(np.array([[1.]]),np.zeros(1),np.ones(1),np.ones(1))
        with self.assertRaises(ValueError):
            main.ratios(np.array([[1.]]),np.ones(1),np.ones(1),-np.ones(1))

    def test_certificate(self):
        r = main.validate(read(main.OUT))
        self.assertEqual(r['groups']['dynamic']['states'],4*4096)
        self.assertEqual(r['groups']['all']['states'],4*32768+10*4096)
        self.assertEqual(len(r['cases']),18)
        for a in r['cases']:
            base = next(k for k in r['cases'] if k['window']==a['window'] and k['survey']==a['survey']
                        and k['scope']==a['scope'] and k['group']=='all')
            self.assertLessEqual(a['support'][2],base['support'][2])
            self.assertGreaterEqual(a['oracle']['floor'],base['oracle']['floor'])
            if a['scope']=='band':
                fixed=[x for x in r['cases'] if x['group']==a['group'] and x['window']==a['window']
                       and x['survey']==a['survey'] and x['scope']!='band']
                for k in fixed:
                    for metric in ('above','below','shortage','floor'):
                        self.assertLessEqual(a['oracle'][metric],k['oracle'][metric])


def same(x,y):
    np.testing.assert_allclose(np.asarray(x,dtype=float),np.asarray(y,dtype=float),atol=1.e-11,rtol=1.e-11)


def real(study,v):
    from scripts.lc_evidence import emp_market_data as market
    r = study/'真实校准_20261225'
    h = study/'第一阶段_产业依据与方程检验/研究复核'
    g = study/'改期与市场_20261225'
    old = study/'生产决策_20261220/Mysteel/monthly.csv'
    saved = read(ROOT/'references/lc_evidence_cross_outlook_20261220.json')
    steel,_ = market.surveys(g)
    def private(key,path):
        return rows(path,read(VERIFY/f'lc_evidence_{key}_20261225.json')['local_sha256'][path.name])
    early = mapped(rows(old,saved['private_sha256'][old.name]),'month')
    late = mapped(private('forecast_extension',g/'排产延续A/核验/monthly.csv'),'month')
    reports = {**early,**late}
    wk = mapped(intake(h,'lc_inventory.csv'),'date')
    routes = mapped(private('emp_routes',r/('工艺'+v)/'routes.csv'),'month')
    p = study/'实据校核_20261225'
    records = private('live_prequote',p/('公告前更新'+v)/'replay.csv')
    dated = mapped([x for x in records if x['spot']=='spot' and x['quote']=='close'],'month')
    require(list(dated)==[m for m in months('2024-08','2026-06') if m!='2025-04'],'Unselected dates')
    ground = {}
    for j,(m,x) in enumerate(dated.items()):
        msg = reports[m]
        require(x['b_day']<msg['plan_reported'][:10]<x['d']<msg['reported'][:10] and
                x['d']<steel[m]['published'][:10],'Announcement order')
        q0 = float(routes[m]['primary_t'])
        for agency in (('steel','smm') if j<12 else ('steel',)):
            if agency=='steel':
                i = iu = float(steel[m]['stock_mysteel'])
                q,d = float(msg['actual_t']),float(msg['actual_half_t'])
            else:
                day = max(s for s in wk if s[:7]==m)
                later = min(s for s in wk if s[:7]>m)
                from calendar import monthrange
                if int(day[-2:])==monthrange(*map(int,m.split('-')))[1]:
                    later = day
                i,iu = (float(wk[t]['smelter_t']) for t in (day,later))
                q,d = float(routes[m]['total_t']),0.
            choices = [stock/rate for stock,rate in product((i,iu),(q-d,q+d,q0-1.5,q0+1.5))]
            ground[agency,m] = [i/q,i/q0,min(choices),max(choices)]
    old = private('live_dated_children',p/('消息更新'+v)/'response.csv')
    prices = {(a['name'],a['month'],a['method']):a for a in old if a['leg']=='same'
              and a['quote']=='spot_close' and a['method'] in ('prior','kernel')}
    require(len(prices)==616,'All layers')
    return ground,dated,prices


def controls(m,x,v):
    positive = m.positive_anchor*np.exp(v[:,:24])
    current = positive[:,2]
    reserve = (m.e/m.p.inventory_survival)*(m.late*x[:,5]+(1.-m.late)*current)
    total = positive[:,17]-m.qref+reserve
    own = total-m.tau*reserve
    require(min(total.min(),own.min())>0.,'Separate physical levels')
    return positive[:,0],positive[:,4],positive[:,5],positive[:,16],total,own


def verify_weights(t,x,v,j,calendar,prices,name):
    parent,child = (controls(t.m,x[k],v[k]) for k in (j,j+1))
    q0,p0,f,notice,total0,_ = parent
    q,p,f1,_,i,d = child
    innovation = np.log(p/np.repeat(f,8))
    b = np.repeat(np.log(f/p0),8)
    g = np.repeat(np.log(notice/q0),8)
    y = np.log(q/np.repeat(notice,8))
    u = np.log(i/np.repeat(total0,8))
    basis = np.log(f1/p)
    forecasts = {}
    for month,known in calendar.items():
        a = ((float(known['prior_basis'])-b)/.025)**2+((float(known['plan'])-g)/.05)**2
        for method in ('prior','kernel'):
            ref = prices[name,month,method]
            same(known['same'],ref['shift'])
            energy = a if method=='prior' else a+((innovation-float(known['same']))/float(ref['sigma']))**2
            prob = np.exp(-energy/2.)
            prob /= prob.sum()
            require(prob.min()>0.,'All states have positive prior and updated mass')
            same([np.average(w,weights=prob) for w in [innovation,y,u,basis]],
                 [ref[k] for k in ('x','quantity','stock','basis')])
            same(1./(prob@prob),ref['ess'])
            forecasts[name,method,month] = [np.sum(prob*(x/q)) for x in (d,i)]+[
                        np.average(x/q,weights=prob*q) for x in (d,i)]+[np.sum(prob*q),np.sum(prob*i)]
    return forecasts,(min(d/q),max(i/q),min(i/q),max(d/q))


def projected(x,y,a,b):
    """Independent signed interval distance by projection of the nearest endpoint."""
    lo = np.maximum(x,a)
    hi = np.minimum(y,b)
    gap = np.clip(lo-hi,0.,None)
    pos = (x>b)
    return dict(above=sum(int(r) for r in x-b>1.e-10),below=sum(int(r) for r in a-y>1.e-10),
                shortage=np.mean(gap*pos),floor=np.linalg.norm(gap)/np.sqrt(len(gap)))


def feasible(x,y,a,b):
    """A linear interval has a feasible endpoint or no feasible point."""
    candidates = [0.,1.]
    for i,j,k,l in zip(x,y,a,b,strict=True):
        if l>k:
            candidates.extend([(i-k)/(l-k),(j-k)/(l-k)])
    for z in candidates:
        if 0<=z<=1:
            v = z*b+(1-z)*a
            if np.max(np.maximum(v-y,x-v))<=1.e-10:
                return 1
    return 0


def inspect(ground,ref,model,bands,results):
    states,prices,score,limits = ref
    for entry in states:
        k = entry['survey'],entry['month']
        same(ground[k],[entry[t] for t in ('matched','primary','low','high')])
    for v in prices:
        k=v['name'],v['method'],v['month']
        same(model[k],[v[t] for t in ('own','physical','own_means','means','q','inventory')])
    def key(x):
        return tuple(x[k] for k in ('group','window','survey','scope'))
    index = {(*key(x),x['method'],x['name']):x for x in score}
    extrema = {(*key(x),x['month']):x for x in limits}
    require(len(index)==len(score) and len(extrema)==len(limits),'Independent scope')
    for case in results:
        group,window,survey,scope = key(case)
        names = [n for n in bands if group=='all' or n.endswith('_6_3')]
        dates = sorted(t for s,t in ground if s==survey and (window=='long' or t<='2025-08'))
        require(len(dates)==case['n'] and len(names)==(14 if group=='all' else 4),'Window')
        first,second,lb,ub=np.array([ground[survey,m] for m in dates]).T
        target = second if scope=='primary' else first
        low,high=(lb,ub) if scope=='band' else (target,target)
        minimum = min(bands[n][0] for n in names)
        maximum = max(bands[n][1] for n in names)
        direct = min(bands[n][2] for n in names)
        same(case['observed'],round(float(target.mean()),2))
        same(case['support'],[round(float(k),2) for k in (minimum,direct,maximum)])
        for k,x in projected(low,high,minimum,maximum).items():
            same(case['oracle'][k],round(float(x),2))
        for m,i,j in zip(dates,low,high,strict=True):
            record=extrema.pop((*key(case),m))
            same([record[q] for q in ('low','high','bottom','top','short','surplus')],
                 [i,j,minimum,maximum,max(0.,i-maximum),max(0.,minimum-j)])
        for method in ('prior','kernel'):
            checks=[]
            for n in names:
                values=np.array([model[n,method,m] for m in dates])
                a,b,c,d=values[:,:4].T
                vals=dict(mean=b.mean(),own=a.mean(),ratio=d.mean(),absolute=np.mean(abs(d-b)),
                     bias=b.mean()-target.mean(),rmse=np.linalg.norm(b-target)/np.sqrt(len(b)),
                     alternative=np.linalg.norm(d-target)/np.sqrt(len(d)),
                     shared=feasible(low,high,a,b),ratio_shared=feasible(low,high,c,d),
                     **projected(low,high,a,b),**{'ratio_'+k:v for k,v in projected(low,high,c,d).items()})
                row=index.pop((*key(case),method,n))
                for k,v in vals.items():
                    same(row[k],v)
                checks.append(vals)
            for label,stat in case[method].items():
                values=[x[label] for x in checks]
                if label.endswith('shared'):
                    same(sum(values),stat)
                else:
                    same([round(float(f(values)),2) for f in (min,max)],stat)
    require(not index and not extrema,'All scores and month bounds')


def local(study,archive,a,b):
    """Reopen each underlying equilibrium once, then match A/B for all observations and ranks."""
    require(a.resolve()!=b.resolve() and read(a/'audit.json')==read(b/'audit.json'),'A/B audit')
    r=main.validate(read(main.OUT))
    require(dict(read(a/'audit.json'),replicas=['A','B'])==r,'Shared report')
    for filename,expected in r['local_sha256'].items():
        require(digest(a/filename)==digest(b/filename)==expected,'A/B output identity')
    data = [real(study,v) for v in ('A','B')]
    require(data[0]==data[1],'Original data identity')
    ground,calendar,prices=data[0]
    headers=mapped(rows(a/'support.csv'),'name')
    model,bands={},{}
    current=None
    for name,meta in headers.items():
        tag,mode,h,j=name.split('_')
        h,j=int(h),int(j)
        if (tag,mode,h)!=current:
            if current:
                del t,x,v
            t,x,v,key=main.c.sc.recovered(study,'A',archive,tag,mode,h)
            current=tag,mode,h
        require(key==meta['artifact'] and x[j+1].shape[0]==int(meta['branches'])==8**(j+1)
                and int(meta['dynamic'])==int(j+2<h) and t.m.npositive==24,'Same states')
        output,band=verify_weights(t,x,v,j,calendar,prices,name)
        same(band,[meta[k] for k in ('lower','upper','floor','own_max')])
        model.update(output)
        bands[name]=band
        print('Checked controls and weights',name,flush=True)
    require(len(model)==616 and len(bands)==14,'No dropped histories')
    inspect(ground,[rows(a/f) for f in ('levels.csv','forecasts.csv','scores.csv','bounds.csv')],
            model,bands,r['cases'])
    print('Verified source levels, both ratio conventions, branch and customer bounds, A/B',r['records'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('study','archive','a','b'):
        p.add_argument('--'+name,type=Path,required=True)
    opts=p.parse_args()
    local(opts.study,opts.archive,opts.a,opts.b)
