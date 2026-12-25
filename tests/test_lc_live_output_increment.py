"""Portable #453 checks and independent authorized replay from the frozen tables."""
import argparse
import csv
import unittest
from collections import defaultdict
from copy import deepcopy
from itertools import product
from json import loads
from math import fsum, log, sqrt
from pathlib import Path
from statistics import median

from scripts.lc_evidence import live_output_increment as inc
from scripts.lc_evidence.record import digest, read, require


class Increment(unittest.TestCase):
    def test_single_success_and_no_gap_bridging(self):
        points = [(0,1,.20,0.,.20),(1,2,.10,0.,0.),(3,4,.10,0.,0.),(4,5,-.05,0.,0.)]
        z,drop = inc.evaluate(points,dict.fromkeys(range(6),(0.,0.)))
        self.assertEqual([r['retained'] for r in drop],[3,2,3,3,2,3])
        self.assertEqual((z['wins'],z['ties'],z['linked'],z['passed']),(1,3,4,False))
        self.assertAlmostEqual(z['largest_gross_pct'],100.)
        self.assertGreater(z['gain'],0.)
        self.assertEqual(z['cumulative'],[z['gain']]*4)

    def test_shared_actual_and_omissions(self):
        limits = {k:inc.log_errors(100+k,k+1) for k in range(6)}
        points = [(0,1,.1,.0,.01),(1,2,-.04,-.05,-.02),
                  (2,3,.2,.3,.08),(4,5,.03,.04,.0)]
        result,drops = inc.evaluate(points,limits)
        for d in [result,*drops]:
            subset = [p for p in points if d.get('month') not in p[:2]]
            gains = []
            for shifts in product(*limits.values()):
                def gain(a,b,y,r,c):
                    reported = y+shifts[b]-shifts[a]
                    return (r-reported)**2-(c-reported)**2
                gains.append(sum(gain(*p) for p in subset))
            self.assertAlmostEqual(d['lower'],min(gains),places=13)
            self.assertAlmostEqual(d['upper'],max(gains),places=13)

    def test_joint_endpoints_cancel(self):
        points = [(k,k+1,.10,0.,.04) for k in range(4)]
        limits = {k:(-.2,.2) if k in (1,2,3) else (0.,0.) for k in range(5)}
        result,drop = inc.evaluate(points,limits)
        self.assertEqual(result['guaranteed'],0)
        self.assertAlmostEqual(result['gain'],result['lower'],places=14)
        self.assertFalse(result['passed'])
        self.assertTrue(any(z['lower']<0 for z in drop))
        robust,_ = inc.evaluate(points,{k:(-.001,.001) for k in limits})
        self.assertTrue(robust['passed'])

    def test_strict_majority(self):
        points = [(k,k+1,.1,0.,.05 if k in (0,3) else 0.) for k in range(4)]
        result,_ = inc.evaluate(points,dict.fromkeys(range(5),(0.,0.)))
        self.assertEqual((result['wins'],result['linked'],result['passed']),(2,5,False))

    def test_invalid_samples(self):
        with self.assertRaises(ValueError):
            inc.log_errors(1,1)
        with self.assertRaises(ValueError):
            inc.evaluate([(0,1,0.,0.,.01)]*3,{})
        with self.assertRaises(ValueError):
            inc.evaluate([(k,k+1,.05,.05,.02) for k in range(3)],dict.fromkeys(range(4),(0.,0.)))

    def test_public_summary(self):
        report = inc.validate(read(inc.OUT))
        self.assertEqual(len(report['groups']),576)
        for injection in ('month','pass','large','exact','common','source'):
            bad = deepcopy(report)
            cell = bad['groups'][0]
            if injection=='month':
                cell['best_month']='x'
            elif injection=='pass':
                cell['passed']=15
            elif injection=='large':
                cell['wins'][-1]=23
            elif injection=='exact':
                cell['gain_pct'][-1]+=.0001
            elif injection=='common':
                bad['common']['main_pass']=not bad['common']['main_pass']
            else:
                bad['sha256_lf'].popitem()
            with self.assertRaises(ValueError):
                inc.validate(bad)


def private_data(study,v):
    """Rebuild targets from route sums and the same publication bases."""
    live = study/'实据校核_20261225'
    old = study/'真实校准_20261225'
    def stream(folder,code,f,root=live):
        path = root/(folder+v)/f
        require(digest(path)==read(inc.UP[code])['local_sha256'][f],'Input digest')
        with path.open(encoding='utf-8-sig',newline='') as src:
            return list(csv.DictReader(src))
    source = {r['target']:r for r in stream('排产','live_plan','issues.csv')}
    routes = {r['month']:r for r in stream('工艺','emp_routes','routes.csv',old)}
    replay = {(r['spot']+'_'+r['quote'],r['month']):r
              for r in stream('公告前更新','live_prequote','replay.csv')}
    messages = defaultdict(dict)
    for r in stream('消息更新','live_dated_children','response.csv'):
        key = (r['name'],r['quote'],r['leg'],r['month'])
        m = r['method']
        require(m not in messages[key],'Unique forecast')
        messages[key][m] = float(r['quantity'])
    require(len(messages)==2352,'Forecast grid')
    return source,routes,replay,dict(messages)


def same(v,z):
    require(abs(float(v)-float(z))<1.e-9,'Independent calculation differs')


def replayed(source,routes,replay,messages,records):
    levels,dates = {},sorted(k for k in routes if '2024-07'<=k<='2026-06')
    require(len(dates)==24,'Movement calendar')
    for d in dates:
        z = routes[d]
        levels['primary',d] = (sum(float(z[k+'_t']) for k in ['sc','mica','salt']),1.5)
        r = source[d]
        levels['survey',d] = (float(r['reported']),float(r['actual_half']))
    bundle = defaultdict(list)
    for r in records:
        d,name,mark,leg = (r[k] for k in ('month','tree','quote','leg'))
        prev = dates[dates.index(d)-1]
        response = messages.pop((name,mark,leg,d))
        q = replay[mark,d]
        h = source[d]
        require(r['previous']==prev and d!='2025-04' and q['same_ok']==q['next_ok']=='True'
                and q['b_day']==r['asof']<h['forecast'][:10]<q['d']<r['later'][:10]
                and r['release']==h['forecast'] and r['later']==h['release'],'Strict release')
        same(h['prior'],source[prev]['reported'])
        same(h['prior_half'],source[prev]['actual_half'])
        for key in ('survey','primary'):
            same(r[key],log(levels[key,d][0])-log(levels[key,prev][0]))
        g = log(float(h['planned']))-log(float(h['prior']))
        same(r['plain'],g)
        for k,c in response.items():
            same(r[k],g+c)
        for key,truth in [('early',True),('initial',d<='2025-09'),
                          ('extension',d>'2025-09'),('clean',not h['flags'])]:
            require(str(truth)==r[key],'Correct window')
            if truth:
                bundle[name,mark,leg,key].append((prev,d,dict(response,plain=0.),float(h['planned'])))
    require(not messages,'All layers checked')
    return bundle,levels


def independent(points,levels,target,a,b):
    """Use execution gaps, not the submitted growth forecasts, to reconstruct losses."""
    path=[]
    for prev,date,signal,plan in points:
        t0,h0 = levels[target,prev]
        t1,h1 = levels[target,date]
        q = log(t1/t0)
        gap = log(t1/plan) if target=='survey' else q-log(plan/levels['survey',prev][0])
        x,y = gap-signal[a],gap-signal[b]
        path.append((prev,date,q,x,y))
    diff = [x*x-y*y for _,_,_,x,y in path]
    def bounds(sub):
        # A level increasing the error gap on the left decreases it on the right.
        slope = defaultdict(float)
        for t0,t1,_,x,y in sub:
            slope[t0] -= x-y
            slope[t1] += x-y
        low,high = {},{}
        for date,c in slope.items():
            t,r = levels[target,date]
            u,v = (log((t-r)/t),log((t+r)/t))
            low[date],high[date] = (u,v) if c>=0 else (v,u)
        def delta(s):
            return fsum((x+s[t1]-s[t0])**2-(y+s[t1]-s[t0])**2 for t0,t1,_,x,y in sub)
        return delta(low),delta(high)
    links = {}
    for d in sorted({k for p in path for k in p[:2]}):
        sub=[p for p in path if d not in p[:2]]
        links[d]=(len(sub),fsum(x*x-y*y for _,_,_,x,y in sub),*bounds(sub))
    base = fsum(p[3]**2 for p in path)
    fit = fsum(p[4]**2 for p in path)
    den = fsum(p[2]**2 for p in path)
    lo,hi = bounds(path)
    gross = fsum(x for x in diff if x>0)
    best = max(0.,max(diff))
    ref = {'n':len(path),'gain':base-fit,'gain_pct':100.*(1.-fit/base),
           'ref_sse':base,'sse':fit,'ref_relative':sqrt(base/den),'relative':sqrt(fit/den),
           'wins':sum(x>1e-12 for x in diff),'ties':sum(abs(x)<=1e-12 for x in diff),
           'largest':best,'largest_base_pct':best*100/base,'lower':lo,'upper':hi,
           'guaranteed':sum(bounds([p])[0]>1e-12 for p in path),'linked_n':len(links),
           'linked':sum(d[1]>1e-12 for d in links.values()),
           'linked_robust':sum(d[2]>1e-12 for d in links.values())}
    if gross:
        ref['largest_gross_pct']=best*100/gross
    ok = lo>1e-12 and min(v[2] for v in links.values())>1e-12 and ref['wins']>len(path)/2.
    return ref,ok,[fsum(diff[:k+1]) for k in range(len(diff))],links


def local(study,left,right):
    cert = read(inc.OUT)
    require(left.resolve()!=right.resolve() and digest(left/'audit.json')==digest(right/'audit.json')
            and dict(read(left/'audit.json'),replicas=['A','B'])==cert,'Paired outputs')
    for key,h in cert['local_sha256'].items():
        require(digest(left/key)==digest(right/key)==h,'Local digest for '+key)
    def stream(name):
        with (left/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            yield from csv.DictReader(f)
    source=private_data(study,'A')
    require(source==private_data(study,'B'),'A/B independently read inputs')
    bundle,levels=replayed(*source,stream('forecasts'))
    count=total=0
    keys = ('tree','quote','leg','window','outcome','reference','method')
    omissions=stream('omissions')
    buckets=defaultdict(list)
    gates={}
    for row in stream('scores'):
        label=tuple(row[k] for k in keys)
        name,q,leg,win,s,a,b=label
        ref,passed,cumulative,deletions=independent(bundle[name,q,leg,win],levels,s,a,b)
        for key,v in ref.items():
            same(row[key],v)
        for v,w in zip(loads(row['cumulative']),cumulative,strict=True):
            same(v,w)
        require(row['passed']==str(passed),'Gate state')
        for day,checks in deletions.items():
            z=next(omissions)
            require(tuple(z[k] for k in keys)==label and day==z['month'],'Endpoint ID')
            for k,w in zip(('retained','gain','lower','upper'),checks,strict=True):
                same(z[k],w)
            total+=1
        buckets[label[1:]].append(ref)
        require(label not in gates,'No repeated result')
        gates[label]=passed
        count+=1
    require(count==8064 and total==140112 and next(omissions,None) is None,'All links and dates')
    for r in cert['groups']:
        key=tuple(r[k] for k in keys[1:])
        metrics=buckets.pop(key)
        require(len(metrics)==14 and sum(gates[(k,*key)] for k in {t[0] for t in gates})==r['passed'],
                'Matched pass counts')
        require(r['positive']==sum(t['gain']>1e-12 for t in metrics)
                and r['majority']==sum(2*t['wins']>t['n'] for t in metrics)
                and r['lower']==sum(t['lower']>1e-12 for t in metrics)
                and r['linked']==sum(t['linked']==t['linked_n'] for t in metrics)
                and r['robust_linked']==sum(t['linked_robust']==t['linked_n'] for t in metrics),
                'Source of changes')
        for f in ('wins','guaranteed','gain_pct','largest_base_pct','largest_gross_pct'):
            z=[p[f] for p in metrics if f in p]
            if f=='largest_gross_pct':
                require(len(z)==r['positive_gross'],'Defined contributions')
            if not z:
                require(not r[f],'No gross gain')
                continue
            values=[min(z),max(z)]
            if f.endswith('_pct'):
                values.insert(1,median(z))
                values=[round(p,0 if f=='largest_gross_pct' else 1) for p in values]
            require(values==r[f],'Coarse distribution')
    require(not buckets,'Every finding is represented')
    names={k[0] for k in gates}
    common=cert['common']
    def keep(name,q,l,w):
        return all(gates[name,q,l,w,s,a,'kernel'] for s,a in
                   product(['primary','survey'],['plain','prior']))
    all_names=names.copy()
    for p in common['panels']:
        passed=[{name for name in names if keep(name,p['quote'],p['leg'],w)}
                for w in ['early','initial','extension','clean']]
        both=set.intersection(*passed)
        require(list(map(len,passed))==p['counts'] and p['all_windows']==len(both),'Cross-target gate')
        all_names&=both
    require(len(all_names)==common['all_checks'] and
            sum(keep(name,'spot_close','same','early') for name in names)==common['main'],'Main gate')
    print('Verified A/B against frozen outputs, 8064 comparisons, 140112 omissions and all 576 groups')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--a',type=Path)
    parser.add_argument('--b',type=Path)
    args=parser.parse_args()
    run=args.study/'实据校核_20261225'
    local(args.study,args.a or run/'产量增量A',args.b or run/'产量增量B')
