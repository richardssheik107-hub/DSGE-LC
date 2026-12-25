"""Portable checks plus a separate read-only reconstruction of the #462 local ledger."""
import argparse
from calendar import monthrange
from copy import deepcopy
from datetime import date
from itertools import product
from math import fsum, log
from pathlib import Path
import unittest

import numpy as np

from scripts.lc_evidence import live_market_follow as src
from scripts.lc_evidence.record import (ROOT,VERIFY,digest,intake,mapped,months,read,require,rows)


class MarketFollow(unittest.TestCase):
    def test_centering_and_omissions(self):
        x = np.array([2.,-2.,.5,3.,2.])
        y = 4.-3.*x
        keep = np.vstack((np.ones(len(x)),1.-np.eye(len(x))))
        for method in ('origin','centered'):
            k = src.weights(x,keep,method)
            for a,m in zip(k,keep,strict=True):
                flag = m.astype(bool)
                expected = np.polyfit(x[flag],y[flag],1)[0] if method=='centered' else (
                           np.dot(x[flag],y[flag])/np.dot(x[flag],x[flag]))
                self.assertAlmostEqual(float(a@y),float(expected))
                self.assertTrue(np.all(a[~flag]==0.))
        with self.assertRaises(ValueError):
            src.weights(np.ones(5),keep,'centered')

    def test_calendar_gaps(self):
        times = [dict(month=t,previous=src.shift(t,-1),after=src.shift(t,1),
                      right_before=t,right_now=src.shift(t,1)) for t in src.PAIR]
        labels,k = src.scenarios(times,'paired')
        lost = {t['month'] for t,w in zip(times,k[labels.index(('linked','2025-04'))]) if not w}
        self.assertEqual(lost,{'2025-03','2025-05'})
        last = k[labels.index(('linked','2025-09'))]
        self.assertEqual(int(last.sum()),11)
        self.assertFalse(last[-1])
        labels,k = src.scenarios(times,'long')
        loss = k[labels.index(('linked','2025-04'))]
        self.assertEqual(int(loss.sum()),11)
        self.assertFalse(loss[src.PAIR.index('2025-05')])

    def test_spot_cancels(self):
        a = dict(code2='contract',spot=2,close2=5,day='1')
        x = dict(code1='contract',spot=6,close1=8,day='2',cpi=10)
        y = dict(day='3',spot=7,cpi=11)
        u,v = [src.prices(a,dict(x,spot=i),y,'spot','close') for i in (6,9)]
        self.assertAlmostEqual(u['excess'],log(70/88))
        self.assertAlmostEqual(u['excess'],v['excess'])
        self.assertNotEqual(u['future'],v['future'])
        self.assertNotEqual(u['basis'],v['basis'])
        self.assertIsNone(src.prices(a,x,None,'spot','close')['excess'])
        with self.assertRaises(ValueError):
            src.prices(a,dict(x,code1='rolled'),y,'spot','close')

    def test_shared_endpoint_bounds(self):
        left = [0,1,3]
        right = [1,2,4]
        z = np.array([[1.,1.,-3.],[-2.,1.,2.]])
        v = np.array([-.8,1.,-.9,.2,-.3])
        lo,hi = src.bounds(z,left,right,v)
        possible = []
        for choice in product((0.,1.),repeat=5):
            x = v*choice
            possible.append(z@(x[right]-x[left]))
        np.testing.assert_allclose(np.min(possible,axis=0),lo)
        np.testing.assert_allclose(np.max(possible,axis=0),hi)

    def test_same_mask(self):
        o = {t:{'close_same':1.,'settle_same':None if t in ('2024-09','2025-12') else 1.}
             for t in src.LONG}
        for w,n,z in zip(src.WINDOW,(12,22,21),(11,20,19),strict=True):
            self.assertEqual(len(src.labels(w,'close',o)),n)
            self.assertEqual(src.labels(w,'close_valid',o),src.labels(w,'settle',o))
            self.assertEqual(len(src.labels(w,'settle',o)),z)
        self.assertNotIn('spot_close_basis',src.release_keys('future'))

    def test_public_data(self):
        r = src.validate(read(src.OUT))
        self.assertEqual(len(r['cells']),44)
        self.assertEqual(r['records'],{'observations.csv':22,'projections.csv':1320,'exclusions.csv':47308})
        for item in (dict(slope=1.011),dict(month='x')):
            bad = deepcopy(r)
            bad['cells'][0]['main'].update(item)
            with self.assertRaises(ValueError):
                src.validate(bad)


def same(x,y):
    require(abs(float(x)-float(y))<2.e-10,'Independent reconstruction disagrees')


def load_raw(study,version):
    from scripts.lc_evidence import emp_market_data as raw, emp_steel_timing_source as source
    run = study/'真实校准_20261225'
    night = study/'改期与市场_20261225'
    home = study/'第一阶段_产业依据与方程检验/研究复核'
    old = study/'生产决策_20261220/Mysteel/monthly.csv'
    def cert(k,file):
        return rows(file,read(VERIFY/('lc_evidence_'+k+'_20261225.json'))['local_sha256'][file.name])
    index = read(ROOT/'references/lc_evidence_cross_outlook_20261220.json')
    plans = mapped(rows(old,index['private_sha256'][old.name]),'month')
    plans.update(mapped(cert('forecast_extension',night/'排产延续A/核验/monthly.csv'),'month'))
    steel,_ = raw.surveys(night)
    routes = mapped(cert('emp_routes',run/('工艺'+version)/'routes.csv'),'month')
    mkt = mapped(cert('emp_market',run/('市场'+version)/'monthly.csv'),'month')
    alt = mapped(cert('emp216_clock',run/'216时点C/same_date.csv'),'day')
    week = {date.fromisoformat(r['date']):float(r['smelter_t']) for r in intake(home,'lc_inventory.csv')}
    work = mapped(intake(home,'monthly_context.csv'),'month')
    clock,_,bars,_ = source.market(run)
    levels = months('2024-07','2026-06')
    def trade(t):
        q = [a for a in clock if a[:7]==t][9]
        require(q==mkt[t]['day'],'Tenth trading session')
        return q
    snapshots = {}
    for t in levels:
        y,m = [int(i) for i in t.split('-')]
        close = date(y,m,monthrange(y,m)[1])
        key = trade(t)
        yr = routes[t]
        primary = sum(float(yr[r+'_t']) for r in ('sc','mica','salt'))
        row = dict(day=key,steel=float(steel[t]['stock_mysteel']),q_steel=float(plans[t]['actual_t']),
                   q_primary=primary,q_total=primary+float(yr['recycle_t']),cpi=float(mkt[t]['cpi']),
                   wind=float(alt[key]['wind']),spot=float(alt[key]['smm']))
        if t<='2025-08':
            low = max(d for d in week if d<=close)
            high = min(d for d in week if d>=close)
            monthly = week[low] if low==high else (
                week[low]*(high-close).days+week[high]*(close-low).days)/(high-low).days
            row.update(last=week[low],right=week[high],calendar=monthly,
                       next_label=high.isoformat()[:7])
            same(row['q_total'],work[t]['lc_output_t'])
        snapshots[t] = row
    def code(m):
        return 'LC'+m[2:4]+m[5:]
    def value(q,day,f):
        data = bars[q][day]
        price = float(data[f[0]])
        valid = min(float(data[k]) for k in ('v','p','l'))>0 and float(data['l'])<=price<=float(data['h'])
        return price,valid
    panel = {}
    for i,t in enumerate(levels[1:],1):
        prev = levels[i-1]
        after = levels[i+1] if i+1<len(levels) else None
        first,now = snapshots[prev],snapshots[t]
        start,mark,stamp = first['day'],now['day'],plans[t]['plan_reported'][:10]
        if stamp==mark:
            require(t=='2025-04','One excluded month')
            continue
        before = max(d for d in clock if d<stamp)
        require(start<before<stamp<mark<plans[t]['reported'][:10],'Pre-announcement signal')
        same(first['q_steel'],plans[t]['prior_t'])
        contracts = [code(t),code(after or '2026-07')]
        row = dict(month=t,previous=prev,after=after or '',right_before=first.get('next_label',''),
                   right_now=now.get('next_label',''))
        for field in ('close','settle'):
            bp = [[value(c,d,field) for d in (start,before)] for c in contracts]
            valid = all(ok for pair in bp for _,ok in pair)
            for leg,((p0,_),(p1,_)) in zip(('same','next'),bp,strict=True):
                row[field+'_'+leg] = log(p1)-log(p0) if valid else None
            old = log(bp[1][0][0])
            current,active = value(contracts[1],mark,field)
            require(active,'Actual basis contract')
            new = log(current)
            for s in ('spot','wind'):
                base = s+'_'+field+'_'
                raw = dict(basis=new-log(now[s]),lag=old-log(first[s]),contract=new-old,
                           nominal=log(now[s])-log(first[s]))
                if after:
                    future = snapshots[after]
                    nominal = log(future[s])-log(now[s])
                    inflation = log(future['cpi'])-log(now['cpi'])
                    left = log(future[s])-new
                    raw.update(next_nominal=nominal,future=nominal-inflation,excess=left-inflation,
                               payout=left,inflation=inflation)
                else:
                    raw.update(dict.fromkeys(('next_nominal','future','excess','payout','inflation')))
                row.update({base+k:x for k,x in raw.items()})
        for f in ('q_steel','q_primary','q_total'):
            row[f] = log(now[f])-log(first[f])
        for source in ('steel','last','calendar'):
            level = now.get(source)
            row[source+'_stock'] = log(level/first[source]) if level else None
            for k in ('matched','primary','total'):
                f = ('q_steel' if source=='steel' else 'q_total') if k=='matched' else 'q_'+k
                row[source+'_'+k] = log(level/now[f])-log(first[source]/first[f]) if level else None
        for k,m in [('low_shift',first),('high_shift',now)]:
            row[k] = log(m['right'])-log(m['last']) if 'right' in now else None
        panel[t] = row
    return panel,snapshots


def extrema(marks,price,source):
    """Conditional on last endpoint, recursively optimize its weight from both of its links."""
    bottom = (0.,0.)
    top = (0.,0.)
    calendar = months('2024-07','2025-08')
    coef = dict(zip(marks,price,strict=True))
    for p,t in zip(calendar,calendar[1:]):
        z = coef.get(t,0.)
        first = source[p]
        second = source[t]
        def step(a,b):
            return z*log(second[b]/first[a])
        low,high = [],[]
        for b in ('last','right'):
            low.append(min(bottom[i]+step(a,b) for i,a in enumerate(('last','right'))))
            high.append(max(top[i]+step(a,b) for i,a in enumerate(('last','right'))))
        bottom,top = low,high
    return min(bottom),max(top)


def independent(panel,stock,window,signal,leg,method):
    full = []
    links = {}
    paired = window=='paired'
    end = '2025-08' if paired else '2026-05' if window=='future' else '2026-06'
    for m,x in panel.items():
        if m>end or (signal!='close' and x['settle_same'] is None):
            continue
        full.append(m)
        links[m]={m,x['previous']}
        if window!='long':
            links[m].add(x['after'])
        if paired:
            links[m].update((x['right_before'],x['right_now']))
    price = ['lag','nominal','contract','basis']
    if window!='long':
        price+=['future','excess','next_nominal','inflation','payout']
    targets = ['_'.join(keys) for keys in product(('spot','wind'),('close','settle'),price)]
    if window!='future':
        stocks = ['steel','last','calendar'] if paired else ['steel']
        targets+=['q_total','q_steel','q_primary']
        targets+=[s+'_'+k for s in stocks for k in ('matched','primary','total','stock')]
    cases={('base',''):full}
    cases.update({('target',m):[t for t in full if t!=m] for m in full})
    for m in sorted(set.union(*links.values())):
        cases['linked',m]=[t for t in full if m not in links[t]]
    zkey=('settle' if signal=='settle' else 'close')+'_'+leg
    for label,marks in cases.items():
        y=np.array([[panel[t][k] for k in targets] for t in marks])
        z=np.array([panel[t][zkey] for t in marks])
        X=np.column_stack((z,np.ones(len(z)))) if method=='centered' else z[:,None]
        fit=np.linalg.lstsq(X,y,rcond=None)[0][0]
        coeff=np.linalg.pinv(X)[0]
        if paired:
            low,high = extrema(marks,coeff,stock)
        for k,beta,col in zip(targets,fit,y.T,strict=True):
            l=h=beta
            if k.startswith(('last_','calendar_')):
                stock_key = k.split('_')[0]+'_stock'
                adjust=coeff@np.array([panel[t][k]-panel[t][stock_key] for t in marks])
                l,h=low+adjust,high+adjust
            vals=abs(coeff*col)
            yield label,k,dict(n=len(marks),slope=beta,lower=l,upper=h,
                               top=vals.max()/vals.sum() if vals.sum()>0 else 0.)


def raw_check(study,version,folder):
    info=read(folder/'audit.json')
    require(dict(info,replicas=['A','B'])==read(src.OUT),'Two private copies and public release')
    def open_rows(name):
        data=rows(folder/name,info['local_sha256'][name])
        require(len(data)==info['records'][name],'Local count')
        return data
    panel,stock=load_raw(study,version)
    original=mapped(open_rows('observations.csv'),'month')
    require(list(panel)==list(original),'Announcement calendar')
    for month,values in panel.items():
        r=original[month]
        require(set(r)==set(values),'Source fields')
        for k,x in values.items():
            if x is None or isinstance(x,str):
                require(r[k]==('' if x is None else x),'No artificial substitution')
            else:
                same(x,r[k])
    def unpack(name,cols):
        data=open_rows(name)
        group={tuple(a[k] for k in ['window','signal','leg','method','target',*cols]):a for a in data}
        require(len(group)==len(data),'Unique specifications')
        return group
    runs=unpack('projections.csv',[])
    removed=unpack('exclusions.csv',['omit','removed'])
    ratings={}
    for param in product(('paired','long','future'),('close','close_valid','settle'),
                         ('same','next'),('origin','centered')):
        bins={}
        for label,k,d in independent(panel,stock,*param):
            key=(*param,k)
            if label[0]=='base':
                source=runs.pop(key)
                bins[k]=dict(base=d,record=source,target=[],linked=[])
                same(d['top'],source['top'])
            else:
                source=removed.pop((*key,*label))
                bins[k][label[0]].append(d)
            for field in ('n','slope','lower','upper'):
                same(d[field],source[field])
        for target,results in bins.items():
            base=results['base']
            sgn=lambda x:int(x>1e-12)-int(x< -1e-12)
            def compare(name,entries):
                sign=sgn(base['slope'])
                b=[e['slope'] for e in entries]
                table={'n':len(entries),'low':min(b),'high':max(b),'lower':min(e['lower'] for e in entries),
                       'upper':max(e['upper'] for e in entries),'same':sum(sgn(v)*sign==1 for v in b),
                       'opposite':sum(sgn(v)*sign==-1 for v in b)}
                for col,val in table.items():
                    same(results['record'][name+'_'+col],val)
                return table
            dates=compare('target',results['target'])
            cuts=compare('linked',results['linked'])
            ratings[(*param,target)]=(base,dates,cuts,sgn(base['slope']))
    require(not runs and not removed and len(ratings)==1320,'All private rows independently checked')
    def coarse(x,scale=10):
        return round(round(x*scale)/scale,2)
    for r in info['cells']:
        w,k,m=r['window'],r['target'],r['method']
        base,dates,cuts,direction=ratings[w,'close','same',m,k]
        a=r['main']
        same(base['n'],a['n'])
        same(coarse(base['slope'],20),a['slope'])
        same(5*round(20*base['top']),a['top_pct'])
        same(direction,a['sign'])
        for kind,stats in [('linked',cuts),('target',dates)]:
            group=a[kind]
            for item in ('n','opposite','same'):
                same(stats[item],group[item])
            require([coarse(stats[x]) for x in ('low','high')]==group['span'],'Omission extrema')
        if 'bracket' in a:
            for tag,z in [('bracket',base),('all_ends',cuts)]:
                require([coarse(z[x]) for x in ('lower','upper')]==a[tag],'Shared endpoints')
            low,high=min(base['lower'],cuts['lower']),max(base['upper'],cuts['upper'])
            same(int(low>1.e-12)-int(high< -1.e-12),a['stable_ends'])
        for field,comps in r['controls'].items():
            pool=[v for (window,s,leg,method,key),v in ratings.items()
                  if (window,s,method)==(w,field,m) and
                  (key==k or (k.startswith('spot_') and key.split('_')[2:]==k.split('_')[2:]))]
            same(len(pool),comps['count'])
            levels=[g['slope'] for g,*_ in pool]
            require([coarse(min(levels)),coarse(max(levels))]==comps['span'],'Alternative bands')
            for sign,label,linked in [(1,'positive','up'),(-1,'negative','down')]:
                same(sum(int(s==sign) for _,_,_,s in pool),comps[label])
                same(sum(int(s==sign and c['same']==c['n']) for _,_,c,s in pool),comps[linked])
    for method,record in info['decomposition'].items():
        for key,z in record.items():
            base=ratings['paired','close','same',method,'spot_close_'+key][0]
            same(coarse(base['slope'],20),z)
    print('Independent observations, slopes, timing bounds, deletions and release checked',version,info['records'])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--a',type=Path,required=True)
    cli.add_argument('--b',type=Path,required=True)
    opt=cli.parse_args()
    require(opt.a.resolve()!=opt.b.resolve() and read(opt.a/'audit.json')==read(opt.b/'audit.json'),
            'Separate matching copies')
    for v,path in zip(('A','B'),(opt.a,opt.b),strict=True):
        raw_check(opt.study,v,path)
