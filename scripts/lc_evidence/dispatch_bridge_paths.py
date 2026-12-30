"""#956. Calendar-matched continuation versus renewed monthly openings."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import (dispatch_bridge_states as s, dispatch_forecast_score as energy,
               dispatch_industry_reach as reach)
from .record import ROOT, read, require, fingerprints, digest, write_json

REG,PUBLIC = s.REG,s.PUBLIC
FILES = list(dict.fromkeys([*s.FILES,*reach.FILES,*energy.FILES,
                            Path(__file__).resolve(),ROOT/'tests/test_lc_dispatch_bridge_paths.py']))
BAND,MARKS,EQ = s.BAND,s.MARKS,s.EQ
spot = s.two.spot
first = s.START
last = tuple(s.old.month(m,1) for m in first)
depth = '2026-03'
SHORT = ('q','s','p','b','near','energy','distance','spread')
MODES = ('carry','reset')


def signature():
    s.signature()
    return s.two.ref.canonical(fingerprints(FILES))


def paired(before,new):
    """Align equal suffixes. The shorter history repeats; never change its marginal weights."""
    n,m = len(before),len(new)
    require((n,m) in ((512,64),(512,512),(4096,64)),'Adjacent target clocks')
    idx = np.arange(n)%m
    require(np.array_equal(np.bincount(idx),np.full(m,n//m)) and
            np.array_equal(np.arange(n)%8,idx%8),'Equal frequency on every shared letter')
    return before,new[idx]


def original(lab,ed):
    old,proof = s.load(lab,ed,'D')
    data = lab/'夜间_20261229/同码现货'/f'rows{ed}.json'
    require(digest(data)==read(spot.PUBLIC)['private'],'Both marks and original controls')
    rows = read(data)
    actual = {d:{k:np.asarray(v) for k,v in rows[d]['actual'].items()} for d in s.DAYS}
    book = s.prior.model(lab,ed)
    prev = s.old.old_receipt(lab,read(s.old.REG))['full']
    require(tuple(prev)==first and tuple(book)==first,'Same address and 20 first months')
    for d in s.DAYS:
        z = old['first'+d]
        EQ(z[:,:6],np.array(rows[d]['model']))
        EQ(actual[d]['close'][:3],actual[d]['settle'][:3])
        if d not in first:
            continue
        d1 = s.old.month(d,1)
        a,b = paired(old['second'+d],old['first'+d1])
        EQ(a[:,4],book[d]['news'])
        k = prev[d]
        length = len(k['shared'])+1
        require(k['next']==d1 and len(old['first'+d1])==8**length and
                [s.old.month(k['reset_boundary'],v) for v in range(1,length+1)]==
                k['shared']+[d1] and
                k['shared']+[d1]==[s.old.month(k['old_survey'],v) for v in
                  range(1,4+int(d==depth))][-length:],'Same dated suffix as #912')
        EQ(a[:,12:14],z[:,10:12].repeat(8,axis=0))
        EQ(np.log(b[:,10:12]/a[:,10:12])-np.log(b[:,12:14]/a[:,12:14]),b[:,1:3]-a[:,1:3])
    return old,actual,proof


def outcomes(x,y):
    require(x.shape[1]>=6 and y.shape==(6,) and np.isfinite(x[:,:5]).all()
            and np.isfinite(y).all(),'Full first leg and actual targets')
    joint = np.isfinite(x[:,5])
    require(joint.all() or not joint.any(),'All or no second-leg quote on a date')
    m = x[:,:5]
    v = energy.metrics(m[:,:4],y[:4],np.zeros(4))
    hit = (abs(m-y[:5])<=BAND) & (spot.sign(m)==spot.sign(y[:5]))
    h = hit[:,1:3].all(1)
    a = hit[:,:4].all(1)
    near = abs(m[:,4]-y[4])<=BAND
    mean = m.mean(0)
    row = dict(error=mean-y[:5],sign=spot.sign(mean)==spot.sign(y[:5]),
               physical=h,core=a,near=near,core_near=a&near,
               energy=v['energy'],distance=v['distance'],spread=v['half_spread'])
    if joint.all():
        legs = x[:,4:6]
        errors = legs-y[4:]
        common = errors.mean(1)
        two = (abs(errors)<=BAND).all(1)
        row.update(both=two,all6=a&two,stock_strip=h&two,common=common,
                   common_band=abs(common)<=BAND,
                   shape=errors[:,1]-errors[:,0])
    return row


def hit_summary(flags):
    # Each first-date tree gets one vote, not one vote per descendant.
    return {k:dict(windows=sum(int(r[k].any()) for r in flags),
                   mass=float(np.mean([np.mean(r[k]) for r in flags])))
            for k in sorted(set(flags[0]).intersection(
                ('physical','core','near','core_near','both','all6','stock_strip','common_band')))}


def summary(result):
    n = len(result)
    err = np.array([r['error'] for r in result])
    hits = np.array([r['sign'] for r in result])
    require(err.shape==(n,5) and hits.shape==err.shape,'One mean for each month')
    joint = [r for r in result if 'common' in r]
    out = dict(n=n,quotes=len(joint),rms=np.sqrt((err*err).mean(0)).tolist(),
               mae=abs(err).mean(0).tolist(),sign=hits.sum(0).tolist(),
               four=sum(int(r.all()) for r in hits[:,:4]),
               hits=hit_summary([{k:r[k] for k in ('physical','core','near','core_near')}
                                 for r in result]))
    for k in ('energy','distance','spread'):
        out[k] = float(np.mean([r[k] for r in result]))
    if joint:
        out['strip'] = hit_summary(joint)
        for name in ('common','shape'):
            out[name] = float(np.mean([np.mean(r[name]**2) for r in joint]))
    return out


def variation(blocks,observed,days):
    require(len(blocks)==len(observed)==len(days)>0 and
            all(a.shape in ((64,),(512,)) and np.isfinite(a).all() for a in blocks),
            'Complete conditional repricings within four transitions')
    center = np.mean([b.mean() for b in blocks])
    calendar = [reach.c._calendar_date(d) for d in days]
    band,_,idx = reach.variation([b-center for b in blocks],calendar)
    # The realized sample mean minimizes sum of squared distances on every path.
    values = [a[i] for a,i in zip(blocks,idx,strict=True)]
    speed = float(np.sqrt(np.mean([np.max((b-center)**2) for b in blocks])))
    require(abs(band['independent']-speed)<1.e-11 and
            abs(np.std(values)-band['witness_sd'])<1.e-11,'Witness and free-address bound')
    return dict(band,observed=float(np.std(observed)),n=len(days),
                outside=bool(np.std(observed)>speed+1.e-10))


def score(left,right,actual,starts,mark):
    records = []
    for d in starts:
        e = s.old.month(d,1)
        a,r = left['second'+d],right['first'+e]
        y = actual[e][mark]
        b = r.copy()
        if d==depth:
            require(len(a)==4096 and np.isnan(a[:,5]).all(),'No third-contract exit')
            b[:,5] = np.nan
        ca,rb = paired(a,b)
        # The second component of the old and the first of the new quote move have
        # the same delivery month. Two consecutive hits require one joint history.
        first_model = left['first'+d]
        parent = outcomes(first_model,actual[d][mark])
        ea,eb = outcomes(a,y),outcomes(b,y)
        row = dict(day=e,carry=ea,reset=eb,n=len(a),unique=len(b),
                   pair_core=[int(np.sum(parent['core'].repeat(8)&h)) for h in
                              (ea['core'],np.tile(eb['core'],len(a)//len(b)))],
                   q_diff=float(np.mean(abs(ca[:,1]-rb[:,1]))),
                   stock_diff=float(np.mean(abs(ca[:,2]-rb[:,2]))),
                   growth=bool(y[2]>0.),pred=[bool(z[:,2].mean()>0.) for z in (a,b)])
        if d!=depth:
            row['real'] = float(y[4:].mean())
            row['x'] = [z[:,4:6].mean(1) for z in (a,b)]
            row['repricing_diff'] = float(np.mean(abs(ca[:,4:6].mean(1)-rb[:,4:6].mean(1))))
        records.append(row)
    all_dates = [r for r in records if 'x' in r]
    out = dict(windows=len(records),addresses=sum(r['n'] for r in records),
               unique_reset=sum(r['unique'] for r in records),
               quote_count=sum(r['n'] for r in all_dates),reset_quotes=sum(r['unique'] for r in all_dates),
               growth=sum(int(r['growth']) for r in records))
    for i,k in enumerate(MODES):
        item = summary([r[k] for r in records])
        item['growth_hit'] = sum(int(r['growth'] and r['pred'][i]) for r in records)
        item['two_core'] = sum(int(r['pair_core'][i]>0) for r in records)
        if all_dates:
            item['support'] = variation([r['x'][i] for r in all_dates],[r['real'] for r in all_dates],
                                        [r['day'] for r in all_dates])
            others = [r for r in all_dates if r['day']!='2026-01']
            if len(others)>=2 and len(others)<len(all_dates):
                item['influence'] = variation([r['x'][i] for r in others],[r['real'] for r in others],
                                               [r['day'] for r in others])
        out[k] = item
    out.update(energy_wins=sum(int(r['carry']['energy']<r['reset']['energy']) for r in records),
               mean_shift=[float(np.mean([r[k] for r in records])) for k in ('q_diff','stock_diff')])
    if all_dates:
        out['common_shift'] = float(np.mean([r['repricing_diff'] for r in all_dates]))
    return out

def decision(primary):
    report = {}
    for mark in MARKS:
        a,b = (primary[mark][k] for k in MODES)
        physical = all(a['rms'][i]<b['rms'][i] for i in (1,2))
        price = all(a['rms'][i]<=b['rms'][i] for i in (0,3)) and a['common']<=b['common']
        report[mark] = dict(physical=physical,price=price,
                            outside=all(z['support']['outside'] for z in (a,b)))
    return dict(by_mark=report,opening=all(z['physical'] and z['price'] for z in report.values()),
                propagation=all(z['outside'] for z in report.values()))


def groups():
    return dict(primary=first,regular=tuple(m for m in first if m!=depth and s.old.month(m,1)!=depth),
                same_root=(s.old.month(depth,-1),),near_only=(depth,),
                original_before=tuple(m for m in first if s.old.month(m,1) in s.ALT),
                original_after=tuple(m for m in first if m in s.ALT))


def edition(lab,ed):
    d,truth,proof = original(lab,ed)
    q,extra = s.load(lab,ed,'quote')
    report = {k:{m:score(d,d,truth,start,m) for m in MARKS} for k,start in groups().items()}
    for key,tables,sub in [('quote_before',(d,q),'original_before'),('quote_after',(q,d),'original_after')]:
        report[key] = {m:score(*tables,truth,groups()[sub],m) for m in MARKS}
    return dict(panels=proof,quote=extra,results=report,verdict=decision(report['primary']))


def build(lab):
    a,b = (edition(lab,ed) for ed in 'AB')
    require(a==b,'A and B must agree at every retained precision')
    raw = dict(id=956,code=signature(),**a)
    return dict(raw,sha=s.two.ref.canonical(raw))


def verify(v):
    require(v['id']==956 and v['code']==signature() and
            v['sha']==s.two.ref.canonical({k:w for k,w in v.items() if k!='sha'})
            and v['panels']['pairs']==176 and v['quote']['pairs']==40 and
            v['panels']['source']==v['quote']['source']==s.signature(),'Signed inputs and outputs')
    report = v['results']
    require(set(report)==set(groups())|{'quote_before','quote_after'} and
            decision(report['primary'])==v['verdict'],'Fixed comparisons')
    for scope,z in report.items():
        n = len(groups()[scope.replace('quote','original')])
        for mark in MARKS:
            r = z[mark]
            require(r['windows']==n and 0<=r['energy_wins']<=n and
                    r['addresses']>=r['unique_reset'] and r['quote_count']>=r['reset_quotes'],
                    'No artificial additional dates')
            if scope=='primary':
                require((n,r['addresses'],r['unique_reset'],r['quote_count'],r['reset_quotes'])==
                        (20,13824,1728,9728,1664),'Twenty histories and nineteen two-leg exits')
            for k in MODES:
                a = r[k]
                require(a['n']==n and len(a['sign'])==len(a['rms'])==len(a['mae'])==5
                        and 0<=min(a['sign'])<=max(a['sign'])<=n
                        and 0<=a['growth_hit']<=r['growth']<=n and 0<=a['two_core']<=n
                        and abs(a['distance']-a['spread']-a['energy'])<1.e-11
                        and np.all(np.array(a['rms'])+1.e-12>=a['mae']),'Marginal counts and losses')
                require(a['quotes']==n-int(depth in groups()[scope.replace('quote','original')])
                        and (a['quotes']>0)==('support' in a),'Keep the missing contract missing')
                for name in ('support','influence'):
                    if name not in a:
                        continue
                    t = a[name]
                    require(t['n']==a['quotes']-int(name=='influence')
                            and 0<=t['witness_sd']<=t['upper']+1.e-10<=t['independent']+2.e-10
                            and t['outside']==(t['observed']>t['independent']+1.e-10),
                            'Conservative common-price support')
    return v['verdict']


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--lab',type=lambda p:Path(p).resolve())
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(args.lab or not args.publish,'Full replay required')
    doc = build(args.lab) if args.lab else read(PUBLIC)
    print(verify(doc))
    if args.publish and not PUBLIC.exists():
        write_json(PUBLIC,doc)
    if args.lab:
        require(read(PUBLIC)==doc,'Same frozen results')
