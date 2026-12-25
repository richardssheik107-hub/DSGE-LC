"""Independent local replay of the 36 daily raw tapes and portable #449 invariants."""
import argparse
from copy import deepcopy
from datetime import date,timedelta
from math import log,sqrt
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_prequote as x
from scripts.lc_evidence.record import digest,mapped,months,read,require,rows


class Prequote(unittest.TestCase):
    def test_strict_cutoff(self):
        days = ['2025-03-06','2025-03-07','2025-03-10','2025-03-11']
        for stamp in ('2025-03-10 18:00','2025-03-10 08:00','2025-03-09 12:00'):
            self.assertEqual(x.prior_day(days,stamp,days[0],days[-1]),days[1])
        with self.assertRaises(ValueError):
            x.prior_day(days,'2025-03-11',days[0],days[-1])

    def test_eligibility(self):
        raw = dict(l=10,h=20,c=19,s=21,v=55,p=7)
        first = x.bar('a','1',dict(raw,s=19,v=150),'settle')
        end = x.bar('a','2',raw,'settle')
        self.assertEqual(x.update(first,end),(log(21/19),False,True))
        with self.assertRaises(ValueError):
            x.update(first,x.bar('b','2',raw,'close'))
        for missing in (None,dict(raw,s=0)):
            self.assertEqual(x.update(first,x.bar('a','2',missing,'settle'))[:2],(None,False))
        self.assertEqual(x.update(first,x.bar('a','2',raw,'close')),(0.,True,True))
        self.assertFalse(x.update(first,x.bar('a','2',dict(raw,p=0),'close'))[1])

    def test_no_level_substitution(self):
        begin = dict(spot=90,cpi=1,q=100,mysteel=100,close1=95)
        end = dict(spot=120,cpi=1.1,q=102,mysteel=101,close1=126,vol1=100,interest1=100)
        release = dict(planned=110,prior=100,flags='')
        base = dict(month='2025-01',d0='2024-12-14',b='2024-12-31',d='2025-01-15',
                    forecast='2025-01-02')
        for k,a,b in [('same',95,114),('next',200,220)]:
            base.update({k:log(b/a),k+'_ok':True,k+'_low':False,
                         k+'_d0':{'price':a},k+'_b':{'price':b}})
        a,b = [x.observation(begin,z,release,'spot','close',base) for z in
               [end,dict(end,spot=300,cpi=1.2,q=110,close1=250)]]
        for field in ('prior_basis','plan','same','next'):
            self.assertEqual(a[field],b[field])
        self.assertAlmostEqual(a['baseline'],log(120/95/1.1))
        self.assertAlmostEqual(a['next_remainder'],log(120/(95*220/200)/1.1))
        self.assertNotAlmostEqual(a['next_remainder'],log(120/220/1.1))
        self.assertAlmostEqual(a['same_remainder'],log(120/114/1.1))

    def test_privacy(self):
        group = [dict(primary=True,clean=True)]*9
        self.assertTrue(x.publishable(group))
        self.assertFalse(x.publishable(group+[dict(primary=True,clean=False)]))

    def test_release(self):
        doc = x.validate(read(x.OUT))
        self.assertEqual(doc['replicas'],['A','B'])
        self.assertEqual(set(doc['local_sha256']),{'bars.csv','replay.csv','scores.csv'})
        self.assertEqual(doc['clock']['n'],22)
        self.assertEqual(doc['cases']['close']['spot']['early']['n'],22)
        self.assertEqual(doc['cases']['settle']['spot']['early']['n'],20)
        stale = deepcopy(doc)
        stale['cases']['close']['spot']['early']['same_tail'] += .001
        with self.assertRaises(ValueError):
            x.validate(stale)


def same(a,b,tol=1.e-11):
    require(abs(float(a)-float(b))<=tol,'Independent replay mismatch')


def independent(records):
    """Work in positive gross ratios first. Compute each RMSE with all four columns."""
    y = np.array([a['outcomes'] for a in records])
    g = np.array([a['plan'] for a in records])
    denom = np.linalg.norm(y,axis=0)
    before = np.array([a['anchors'] for a in records])
    result = dict(n=len(records))
    for j,name in enumerate(['baseline','same','next']):
        fit = np.zeros_like(y)
        fit[:,0] = np.log(before[:,j])
        fit[:,1] = g
        errors = y-fit
        ratio = np.linalg.norm(errors,axis=0)/denom
        result.update({name+'_p':ratio[0],name+'_joint':np.linalg.norm(ratio)/2.,'q':ratio[1]})
        if not j:
            e0 = errors[:,0]
            norm2 = e0@e0
            continue
        e = errors[:,0]
        step = e0-e
        result.update({name+'_shift':step@step/norm2,name+'_tail':e@e/norm2,
              name+'_cross':2.*step@e/norm2,name+'_reduction':(e0-e)@(e0+e)/norm2,
              name+'_wins':int(np.sum(abs(e)<abs(e0)))})
    result['spread_rms'] = np.linalg.norm(np.log(before[:,1]/before[:,2]))/sqrt(norm2)
    return result


def reconstruct(study,v,folder):
    from tests.test_lc_emp_steel_timing import reconstruct as daily
    from tests.test_lc_live_plan import source_levels
    base = study/'真实校准_20261225'
    live = study/'实据校核_20261225'
    contracts,dates = daily(base)
    issues = mapped(rows(live/('排产'+v)/'issues.csv'),'target')
    articles = source_levels(study,issues)
    clocks = mapped(rows(base/'市场A/clocks.csv'),'day')
    wind = mapped(rows(base/'216时点C/same_date.csv'),'day')
    production = mapped(rows(base/('工艺'+v)/'routes.csv'),'month')
    def primary(t):
        return sum(float(production[t][i+'_t']) for i in ('sc','mica','salt'))
    bars = rows(folder/'bars.csv')
    keyed = {(z['month'],z['quote'],z['leg'],z['day']):z for z in bars}
    tape = rows(folder/'replay.csv')
    seen = {(r['month'],r['quote'],r['spot']):r for r in tape}
    checked,targets = 0,[]
    for t in months('2024-08','2026-06'):
        first = date.fromisoformat(t+'-01')
        prev = (first-timedelta(days=1)).strftime('%Y-%m')
        pair = ['LC'+d.strftime('%y%m') for d in [first,first+timedelta(days=32)]]
        d0,d = [[q for q in dates if q.startswith(u)][9] for u in (prev,t)]
        issue = articles[t]
        ann = issue['f'][:10]
        require(d0<ann<=d<issue['r'][:10],'Clock')
        if ann==d:
            require(t=='2025-04','Unexpected same date')
            continue
        b = max(day for day in dates if day<ann)
        for quote,raw in [('close','c'),('settle','s')]:
            stamps,ok,thin = {},{},{}
            for leg,code in zip(['same','next'],pair,strict=True):
                px = []
                fine,small = True,False
                for day in (k for k in dates if d0<=k<=b):
                    tag = 'd0' if day==d0 else 'b' if day==b else 'inside'
                    z = keyed[t,quote,leg,day]
                    checked += 1
                    dayrow = contracts[code][day]
                    val,vol,oi,low,high = [float(dayrow[i]) for i in (raw,'v','p','l','h')]
                    require(z['code']==code and z['mark']==tag,'Fixed original expiry')
                    for name,value in [('raw_price',val),('vol',vol),('interest',oi),('low',low),('high',high)]:
                        same(z[name],value)
                    require(z['missing']==str(val<=0) and z['active']==str(min(vol,oi)>0)
                         and z['thin']==str(0<vol<100) and z['in_range']==str(0<low<=val<=high),
                         'Daily flags')
                    if day in (d0,b):
                        fine &= min(vol,oi)>0 and 0<low<=val<=high
                        small |= 0<vol<100
                        px.append(val)
                stamps[leg],ok[leg],thin[leg] = px,fine,small
            roll = float(contracts[pair[1]][d][raw])
            for spot in ['spot','wind']:
                u = seen[t,quote,spot]
                require((u['d0'],u['b_day'],u['d'],u['forecast'])==(d0,b,d,issue['f']),'Dates')
                p0,p = [float((clocks if spot=='spot' else wind)[day][spot]) for day in (d0,d)]
                F,Fb = stamps['same']
                H,Hb = stamps['next']
                anchors = (F/p0,Fb/p0,(F*Hb)/(H*p0))
                def gross(k):
                    return float(clocks[d][k])/float(clocks[d0][k])
                signed = [log(p/p0/gross('cpi')),log(primary(t)/primary(prev)),
                          log(gross('mysteel')),log(roll/p)]
                for k,val in zip(('p','q','u','basis'),signed,strict=True):
                    same(u[k],val)
                g = log(issue['p']/issue['prior'])
                same(g,u['plan'])
                same(u['prior_basis'],log(anchors[0]))
                same(u['baseline'],signed[0]-log(anchors[0]))
                for j,leg in enumerate(('same','next'),1):
                    same(u[leg],log(anchors[j]/anchors[0]))
                    same(u[leg+'_remainder'],signed[0]-log(anchors[j]))
                    require(str(ok[leg])==u[leg+'_ok'] and str(thin[leg])==u[leg+'_low'],'Eligibility')
                targets.append(dict(quote=quote,spot=spot,early=True,initial=t<'2025-10',
                             extension=t>='2025-10',clean=not issues[t]['flags'],plan=g,
                             outcomes=signed,anchors=anchors,valid=all(ok.values()),
                             nonthin=all(ok.values()) and not any(thin.values())))
    require(checked==len(bars)==len(keyed) and len(targets)==len(tape)==len(seen)==88,'Private coverage')
    return targets


def replay(study,version,folder):
    doc = x.validate(read(folder/'audit.json'))
    if x.OUT.exists():
        require(dict(doc,replicas=['A','B'])==read(x.OUT),'Published replica')
    for key,h in doc['local_sha256'].items():
        require(digest(folder/key)==h,'Private table digest')
    targets = reconstruct(study,version,folder)
    tables = rows(folder/'scores.csv')
    keys = set()
    for tab in tables:
        key = (tab['quote'],tab['spot'],tab['window'],tab['sample'])
        require(key not in keys,'Distinct comparisons')
        keys.add(key)
        q,s,w,c = key
        data = [r for r in targets if r['quote']==q and r['spot']==s and r[w] and r[c]]
        direct = independent(data)
        for k,z in direct.items():
            same(z,tab[k])
            if c=='valid':
                same(z,doc['cases'][q][s][w][k],5.01e-7)
    require(len(keys)==32,'All quality checks')
    print('Independent endpoint, exposure and score audit passed',version,len(keys))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--version',choices=['A','B'],required=True)
    parser.add_argument('--folder',type=Path,required=True)
    args = parser.parse_args()
    replay(args.study,args.version,args.folder)
