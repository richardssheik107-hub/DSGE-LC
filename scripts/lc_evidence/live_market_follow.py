"""#462. Market observations only. No fitted states or changed forecasting rule."""
import argparse
from itertools import product
from math import log, isfinite, isclose
from pathlib import Path

import numpy as np

from .record import (ROOT, VERIFY, read, rows, mapped, require, months, digest, fingerprints,
                     check_hashes, finish, write_json, private_directory)

DOC = ROOT/'references/lc_evidence_live_market_follow_20261225.json'
require(digest(DOC,True)=='9bf0ad7fa3bf8a617d005ae5aa8a0c140fae8fd9d1018665753cb4a28919ead6',
        'Changed design')
P,OUT = read(DOC),VERIFY/DOC.name
CERT = {k:VERIFY/('lc_evidence_'+k+'_20261225.json') for k in P['sources']}
FILES = [DOC,*CERT.values(),Path(__file__).resolve(),ROOT/'tests/test_lc_live_market_follow.py']
CAL = months('2024-07','2026-07')
PAIR,LONG = [[x for x in months(*P[s]) if x!=P['excluded']] for s in ('paired','long')]
SIG,LEG,SPOT,FIELD,METHOD = [P[s] for s in ('signals','legs','spots','fields','methods')]
WINDOW = ('paired','long','future')
SCOPES = ('steel','last','calendar')
NOW = ('basis','lag','contract','nominal')
NEXT = ('future','excess','next_nominal','inflation','payout')
DEN = ('steel','primary','total')
EPS = P['eps']
KEYS = ['window','signal','leg','target','method']
MAIN = ('basis','future','excess')
BOOK = ('observations.csv','projections.csv','exclusions.csv')


def equal(x,y):
    require(isclose(float(x),float(y),rel_tol=1e-11,abs_tol=1e-11),'Market accounting')


def shift(t,n):
    i = CAL.index(t)+n
    require(0<=i<len(CAL),'Calendar range')
    return CAL[i]


def prices(first,now,later,spot,field):
    """A quoted current basis and a lead return with a *shared* price."""
    s0,s1 = float(first[spot]),float(now[spot])
    f0,f1 = float(first[field+'2']),float(now[field+'1'])
    require(first['code2']==now['code1'] and first['day']<now['day'],'Same follow-on LC')
    b = log(f1/s1)
    data = dict(basis=b,lag=log(f0/s0),contract=log(f1/f0),nominal=log(s1/s0))
    equal(b,data['lag']+data['contract']-data['nominal'])
    if later is None:
        return dict(data,**dict.fromkeys(NEXT))
    require(now['day']<later['day'],'A later session')
    s2 = float(later[spot])
    c = float(later['cpi'])/float(now['cpi'])
    future = log((s2/s1)/c)
    excess = future-b
    payout = log(s2/f1)
    equal(excess,payout-log(c))
    return dict(data,future=future,excess=excess,next_nominal=log(s2/s1),inflation=log(c),payout=payout)


def observations(study,version):
    require(version in ('A','B'),'Edition')
    for k,f in CERT.items():
        require(digest(f,True)==P['sources'][k],'Changed inputs '+k)

    def load(key,folder,file):
        area = '真实校准_20261225' if key.startswith('emp_') else '实据校核_20261225'
        return rows(study/area/(folder+version)/file,read(CERT[key])['local_sha256'][file])

    cal = mapped([x for x in load('live_curve','曲线','strip.csv') if x['rank']=='10'],'month')
    notice = mapped(load('live_plan','排产','issues.csv'),'target')
    market = mapped(load('emp_market','市场','monthly.csv'),'month')
    route = mapped(load('emp_routes','工艺','routes.csv'),'month')
    tape = load('live_prequote','公告前更新','replay.csv')
    replay = {(x['month'],x['spot'],x['quote']):x for x in tape}
    require(len(tape)==len(replay)==4*len(LONG),'Separate dated markets')
    anchors = mapped([x for x in load('live_inventory_clock','厂库月界','labels.csv')
                      if x['archive']=='intake'],'month')
    gaps = {}
    for m in CAL[:-1]:
        x,r,u = cal[m],market[m],route[m]
        require(x['day']==r['day'] and x['day'][:7]==m and r['published'][:7]>m,'Stock dating')
        for k in ('mysteel','spot','q','cpi'):
            equal(x[k],r[k])
        equal(r['q'],u['primary_t'])
        if m in anchors:
            s = anchors[m]
            equal(s['steel'],r['mysteel'])
            equal(s['last'],r['smm'])
            equal(float(r['q'])+float(r['recycle']),u['total_t'])
            if s['right']:
                gaps[m] = s['right_label'][:7]
                require(gaps[m] in (m,shift(m,1)) and s['last_label'][:7]==m and
                        0<=float(s['fraction'])<=1.,'Intake weekly endpoints')
    require(len(gaps)==14 and not any(cal[CAL[-1]][k] for k in (*SPOT,'cpi')),
            'No extrapolation of the last return or later inventory')
    require(notice[P['excluded']]['forecast'][:10]==cal[P['excluded']]['day'],'Same-day exclusion')

    def stock(m):
        x = anchors[m]
        l,r,f = [float(x[k]) for k in ('last','right','fraction')]
        return l,l+(r-l)*f,log(r/l)

    obs = {}
    for m in LONG:
        prev,nxt = shift(m,-1),shift(m,1)
        a,b = cal[prev],cal[m]
        last = cal[nxt] if m!=LONG[-1] else None
        r = notice[m]
        require(a['day']<r['forecast'][:10]<b['day']<r['release'][:10] and
                a['code1']==b['code0'] and a['code2']==b['code1'],'Earlier bulletin')
        equal(r['prior'],notice[prev]['reported'])
        raw = dict(month=m,previous=prev,after=nxt if last else '',right_before=gaps.get(prev,''),
                   right_now=gaps.get(m,''))
        for f in FIELD:
            main = replay[m,'spot',f]
            require(main['d']==b['day'] and main['d0']==a['day'] and main['forecast']==r['forecast']
                    and main['d0']<main['b_day']<r['forecast'][:10],'Strict information clock')
            ok = all(main[k+'_ok']=='True' for k in LEG)
            for k in LEG:
                raw[f+'_'+k] = float(main[k]) if ok else None
            for s in SPOT:
                alt = replay[m,s,f]
                require(all(alt[k]==main[k] for k in ('same','next','same_ok','next_ok','d','b_day')),
                        'Common signal')
                q = prices(a,b,last,s,f)
                equal(q['basis'],alt['basis'])
                raw.update({s+'_'+f+'_'+key:x for key,x in q.items()})
        raw['q_steel'] = log(float(r['reported'])/float(r['prior']))
        raw['q_primary'] = log(float(b['q'])/float(a['q']))
        def amount(t):
            return float(market[t]['q'])+float(market[t]['recycle'])
        raw['q_total'] = log(amount(m)/amount(prev))
        raw['steel_stock'] = log(float(b['mysteel'])/float(a['mysteel']))
        equal(raw['steel_stock'],main['u'])
        equal(raw['q_primary'],main['q'])
        if m in PAIR:
            l0,y0,r0 = stock(prev)
            l1,y1,r1 = stock(m)
            raw.update(last_stock=log(l1/l0),calendar_stock=log(y1/y0),low_shift=r0,high_shift=r1)
        else:
            raw.update(last_stock=None,calendar_stock=None,low_shift=None,high_shift=None)
        for source in SCOPES:
            for key,den in [('matched','steel' if source=='steel' else 'total'),
                            ('primary','primary'),('total','total')]:
                u = raw[source+'_stock']
                raw[source+'_'+key] = None if u is None else u-raw['q_'+den]
        obs[m] = raw

    rolling = load('live_basis_expectations','价格预期','details.csv')
    cases = set(x['name'] for x in rolling)
    keys = {(x['name'],x['quote'],x['method'],x['month']) for x in rolling}
    wanted = {(n,s+'_'+f,w,m) for n,s,f,w,m in product(cases,SPOT,FIELD,('prior','kernel'),LONG)
              if obs[m][f+'_same'] is not None}
    require(len(cases)==14 and len(keys)==len(rolling)==2352 and keys==wanted,'All #457 quotes')
    for x in rolling:
        o,k = obs[x['month']],x['quote']+'_'
        equal(o[k+'basis'],x['actual'])
        if x['realized']:
            equal(o[k+'future'],x['realized'])
        else:
            require(x['month']==LONG[-1] and o[k+'future'] is None,'One missing month')
    joint = load('live_stock_target','库存目标','links.csv')
    require(len(joint)==182 and {(r['name'],r['month']) for r in joint}
            ==set(product(cases,LONG[:13])),'Full inventory archive')
    for x in joint:
        if x['month'] in PAIR:
            o = obs[x['month']]
            for k in SCOPES:
                equal(x[k],o[k+'_stock'])
            for k in DEN:
                equal(x['q_'+k],o['q_'+k])
            equal(x['shift'],o['close_same'])
            equal(x['realized_basis'],o['spot_close_basis'])
    return obs


def targets(window):
    prices = NOW if window=='long' else NOW+NEXT
    fields = ['_'.join(x) for x in product(SPOT,FIELD,prices)]
    if window!='future':
        fields += ['q_'+q for q in DEN]
        sources = SCOPES if window=='paired' else SCOPES[:1]
        fields += [s+'_'+k for s,k in product(sources,('stock','matched','primary','total'))]
    return fields


def labels(window,signal,obs):
    pool = {'paired':PAIR,'long':LONG,'future':LONG[:-1]}[window]
    field = 'close' if signal=='close' else 'settle'
    dates = [m for m in pool if obs[m][field+'_same'] is not None]
    require(len(dates)==len(pool)-(0 if signal=='close' else 1 if window=='paired' else 2),'Eligible links')
    return dates


def scenarios(panel,window):
    """Keep one common mask per block of identities, including t+1 and inventory labels."""
    deps = []
    for x in panel:
        used = {x['previous'],x['month']}
        if window!='long':
            used.add(x['after'])
        if window=='paired':
            used.update((x['right_before'],x['right_now']))
        require('' not in used,'Complete links')
        deps.append(used)
    all_months = sorted(set.union(*deps))
    tags = [('base','')]+[('target',x['month']) for x in panel]+[('linked',m) for m in all_months]
    mask = [[(m!=x['month'] if k=='target' else m not in used) for x,used in zip(panel,deps,strict=True)]
            for k,m in tags]
    require(min(map(sum,mask))>=7 and all(sum(row)<len(panel) for row in mask[1:]),'Linked months')
    return tags,np.array(mask,dtype=float)


def weights(z,mask,method):
    """Rows map a target vector to its slope, recomputing means after each omission."""
    require(method in METHOD and mask.shape[1]==len(z) and np.all(mask.sum(1)>=3),'Sample')
    center = (mask@z)/mask.sum(1) if method=='centered' else np.zeros(len(mask))
    k = mask*(z[None,:]-center[:,None])
    d = np.square(k).sum(1)
    require(np.all(d>EPS),'Variation in price change')
    a = k/d[:,None]
    np.testing.assert_allclose(a@z,1.,rtol=0.,atol=1.e-11)
    if method=='centered':
        np.testing.assert_allclose(a.sum(1),0.,rtol=0.,atol=1.e-11)
    return a


def bounds(coeff,previous,current,ranges):
    """Shared uncertain log level. No independent picking on the two adjacent links."""
    effect = np.zeros((len(coeff),len(ranges)))
    for k,(p,t) in enumerate(zip(previous,current,strict=True)):
        effect[:,p] -= coeff[:,k]
        effect[:,t] += coeff[:,k]
    impact = effect*ranges[None,:]
    return np.minimum(impact,0.).sum(1),np.maximum(impact,0.).sum(1)


def sign(x):
    return int(x>EPS)-int(x< -EPS)


def analyze(obs,window,signal,leg,method):
    dates = labels(window,signal,obs)
    panel = [obs[m] for m in dates]
    tags,mask = scenarios(panel,window)
    col = ('settle' if signal=='settle' else 'close')+'_'+leg
    z = np.array([r[col] for r in panel])
    a = weights(z,mask,method)
    keys = targets(window)
    y = np.array([[r[k] for k in keys] for r in panel],dtype=float)
    require(np.isfinite(y).all(),'No unavailable targets')
    point = a@y
    fits = dict(zip(keys,point.T,strict=True))
    def verify(x,b):
        np.testing.assert_allclose(x,b,rtol=0.,atol=1.e-10)
    for s,f in product(SPOT,FIELD):
        p = lambda k:fits[s+'_'+f+'_'+k]
        verify(p('basis'),p('lag')+p('contract')-p('nominal'))
        if window!='long':
            verify(p('future'),p('inflation')*(-1.)+p('next_nominal'))
            verify(p('excess'),p('future')-p('basis'))
            verify(p('excess'),p('payout')-p('inflation'))
    for s in SCOPES:
        if s+'_stock' in fits:
            for k in ('matched','primary','total'):
                den = k if k!='matched' else 'steel' if s=='steel' else 'total'
                verify(fits[s+'_'+k],fits[s+'_stock']-fits['q_'+den])
    if window=='paired':
        shifts = {}
        for x in panel:
            for k,v in [('previous','low_shift'),('month','high_shift')]:
                if x[k] in shifts:
                    equal(x[v],shifts[x[k]])
                shifts[x[k]]=x[v]
        names = sorted(shifts)
        low,high = bounds(a,[names.index(x['previous']) for x in panel],
                            [names.index(x['month']) for x in panel],np.array([shifts[k] for k in names]))
    full,private = [],[]
    for i,key in enumerate(keys):
        cutting = dict(window=window,signal=signal,leg=leg,target=key,method=method)
        proj = point[:,i]
        if key.startswith(('last_','calendar_')):
            base = fits[key.replace('calendar_','last_')]
            lower,upper = base+low,base+high
            require(np.all(lower<=proj+EPS) and np.all(upper>=proj-EPS),'Joint weekly range')
        else:
            lower,upper = proj,proj
        sy = sign(proj[0])
        gross = abs(a[0]*y[:,i])
        top = float(gross.max()/gross.sum()) if gross.sum()>0 else 0.
        row = dict(**cutting,n=len(panel),slope=proj[0],lower=lower[0],upper=upper[0],top=top)
        for k,start,stop in [('target',1,1+len(panel)),('linked',1+len(panel),len(mask))]:
            v = proj[start:stop]
            row.update({k+'_n':len(v),k+'_low':min(v),k+'_high':max(v),
                        k+'_opposite':sum(sign(b)*sy<0 for b in v),
                        k+'_same':sum(sign(b)*sy>0 for b in v),
                        k+'_lower':min(lower[start:stop]),k+'_upper':max(upper[start:stop])})
        full.append(row)
        for j,(k,m) in enumerate(tags[1:],1):
            private.append(dict(**cutting,omit=k,removed=m,n=int(mask[j].sum()),
                                slope=proj[j],lower=lower[j],upper=upper[j]))
    return full,private


def grid(x,base=20):
    return round(round(float(x)*base)/base,2)


def span(seq):
    return [grid(min(seq),10),grid(max(seq),10)]


def direction(r):
    k = sign(r['slope'])
    return k if r['linked_same']==r['linked_n'] else 0


def summary(r):
    row = dict(n=r['n'],slope=grid(r['slope']),sign=sign(r['slope']),
               top_pct=int(round(r['top']*20))*5)
    for k in ('target','linked'):
        row[k] = dict(n=r[k+'_n'],opposite=r[k+'_opposite'],same=r[k+'_same'],
                      span=span([r[k+'_low'],r[k+'_high']]))
    if r['target'].startswith(('last_','calendar_')):
        row['bracket'] = span([r['lower'],r['upper']])
        row['all_ends'] = span([r['linked_lower'],r['linked_upper']])
        row['stable_ends'] = int(min(r['lower'],r['linked_lower'])>EPS)-int(max(
                                    r['upper'],r['linked_upper'])< -EPS)
    return row


def release_keys(window):
    # Do not give the one-observation difference between 22- and 21-month basis samples.
    main = {'paired':MAIN,'long':('basis',),'future':MAIN[1:]}[window]
    names = ['spot_close_'+k for k in main]
    if window!='future':
        for source in SCOPES if window=='paired' else ('steel',):
            names.extend(source+'_'+k for k in ('stock','matched','primary','total'))
    return names


def group(records):
    index = {tuple(r[k] for k in KEYS):r for r in records}
    require(len(index)==len(records),'Unique panels')
    cells = []
    for window in WINDOW:
        for target,method in product(release_keys(window),METHOD):
            main = index[window,'close','same',target,method]
            price = target.startswith('spot_close_')
            refs = [s+'_'+f+'_'+target.split('_')[-1] for s,f in product(SPOT,FIELD)] if price else [target]
            def count(signal):
                group = [index[window,signal,l,k,method] for k,l in product(refs,LEG)]
                return dict(n=group[0]['n'],count=len(group),span=span([r['slope'] for r in group]),
                            positive=sum(sign(r['slope'])>0 for r in group),
                            negative=sum(sign(r['slope'])<0 for r in group),
                            up=sum(direction(r)>0 for r in group),down=sum(direction(r)<0 for r in group))
            cells.append(dict(window=window,target=target,method=method,main=summary(main),
                              controls={s:count(s) for s in SIG}))
    return cells


def decomposition(records):
    secondary = ['lag','contract','nominal','next_nominal','inflation','payout']
    return {m:{k:grid(next(r['slope'] for r in records if r['window']=='paired' and r['method']==m
                      and r['signal']=='close' and r['leg']=='same' and r['target']=='spot_close_'+k))
              for k in secondary} for m in METHOD}


def calculate(study,version):
    obs = observations(study,version)
    projections,exclusions = [],[]
    for spec in product(WINDOW,SIG,LEG,METHOD):
        full,raw = analyze(obs,*spec)
        projections.extend(full)
        exclusions.extend(raw)
    tables = dict(zip(BOOK,[list(obs.values()),projections,exclusions],strict=True))
    r = dict(id=462,sha256_lf=fingerprints(FILES),records={k:len(v) for k,v in tables.items()},
             cells=group(projections),decomposition=decomposition(projections))
    return r,tables


def sizes():
    d = 0
    n = 0
    for w,s,l,m in product(WINDOW,SIG,LEG,METHOD):
        dates = {'paired':PAIR,'long':LONG,'future':LONG[:-1]}[w]
        count = len(dates)-(0 if s=='close' else 1 if w=='paired' else 2)
        n += len(targets(w))
        d += (count+(15 if w=='paired' else 24))*len(targets(w))
    return n,d


def validate(r):
    check_hashes(r,FILES)
    require(set(r)=={'id','sha256_lf','records','cells','decomposition','local_sha256','replicas'}
            and r['id']==462 and r['replicas']==['A','B'] and set(r['local_sha256'])==set(BOOK)
            and all(len(bytes.fromhex(v))==32 for v in r['local_sha256'].values()),'Scope')
    n,d = sizes()
    counts = r['records']
    require(set(counts)==set(BOOK) and counts[BOOK[0]]==22 and counts[BOOK[1]]==n
            and counts[BOOK[2]]==d,'Complete windows and exclusions')
    def coarse(x,base):
        return type(x) in (int,float) and isfinite(x) and grid(x,base)==x
    def interval(x):
        return len(x)==2 and x[0]<=x[1] and all(coarse(v,10) for v in x)
    def nonnegative(*args):
        return all(type(i) is int and i>=0 for i in args)
    require(list(r['decomposition'])==METHOD,'Two conventions')
    for m,v in r['decomposition'].items():
        require(list(v)==['lag','contract','nominal','next_nominal','inflation','payout']
                and all(coarse(x,20) for x in v.values()),'Coarse price decomposition')
    targets_main = [(w,k,m) for w in WINDOW for k,m in product(release_keys(w),METHOD)]
    require(len(r['cells'])==len(targets_main),'Fixed cells')
    for row,(w,k,m) in zip(r['cells'],targets_main,strict=True):
        n = {'paired':12,'long':22,'future':21}[w]
        require(set(row)=={'window','target','method','main','controls'}
                and (row['window'],row['target'],row['method'])==(w,k,m),'No private labels')
        e = row['main']
        extra = k.startswith(('last_','calendar_'))
        keep = {'n','slope','sign','top_pct','target','linked'}
        require(set(e)==(keep|{'bracket','all_ends','stable_ends'} if extra else keep)
                and e['n']==n and coarse(e['slope'],20) and e['sign'] in (-1,0,1)
                and (not e['slope'] or e['sign']==sign(e['slope'])) and 0<=e['top_pct']<=100
                and e['top_pct']%5==0,'Coarse main result')
        if extra:
            require(interval(e['bracket']) and interval(e['all_ends'])
                    and e['stable_ends'] in (0,e['sign']),'Joint bounds')
        for name in ('target','linked'):
            y = e[name]
            require(set(y)=={'n','same','opposite','span'} and interval(y['span'])
                    and y['n']==(n if name=='target' else 15 if w=='paired' else 24)
                    and nonnegative(y['same'],y['opposite']) and y['same']+y['opposite']<=y['n'],
                    'Date sensitivity')
        require(list(row['controls'])==SIG,'Quotes')
        for s,z in row['controls'].items():
            require(set(z)=={'n','count','span','positive','negative','up','down'} and interval(z['span'])
                    and z['n']==n-(0 if s=='close' else 1 if w=='paired' else 2)
                    and z['count']==(8 if k.startswith('spot_') else 2)
                    and nonnegative(z['up'],z['down'],z['positive'],z['negative'])
                    and z['up']<=z['positive'] and z['down']<=z['negative']
                    and z['positive']+z['negative']<=z['count'],'Matched and crossed quotes')
    return r


def run(study,version,dest,match=None,publish=False):
    require(not dest.resolve().is_relative_to(ROOT) and version in ('A','B')
            and (match is not None)==(version=='B') and (not publish or match is not None),
            'Local A followed by separate B')
    info,tables = calculate(study,version)
    r = finish(private_directory(dest),info,tables)
    final = validate(dict(r,replicas=['A','B']))
    if match:
        require(match.resolve()!=dest.resolve() and read(match/'audit.json')==r and
                all(digest(match/name)==h for name,h in r['local_sha256'].items()),'Different releases')
        if OUT.exists():
            require(final==read(OUT),'Certificate changed')
        elif publish:
            write_json(OUT,final)
    print(version,r['records'])


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--study',type=Path,required=True)
    cli.add_argument('--version',choices=('A','B'),required=True)
    cli.add_argument('--dest',type=Path,required=True)
    cli.add_argument('--match',type=Path)
    cli.add_argument('--public',action='store_true')
    a = cli.parse_args()
    run(a.study,a.version,a.dest,a.match,a.public)
