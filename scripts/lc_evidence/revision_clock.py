"""Joint forecast releases. Pre-scoped time windows, disjoint cash endpoints and close stamps."""
import argparse
from bisect import bisect_left, bisect_right
from datetime import datetime, timedelta
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from . import expiry_clock as ec, plan_vintages as pv
from .record import (VERIFY, check_hashes, close, digest, fingerprints, finish, mapped,
                     months, private_directory, read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_revision_clock_20261223.json'
SPEC = VERIFY/'lc_evidence_revision_clock_scope_20261223.json'
SCOPE_HASH = '1a8e4fcb0054769385c0a61569d2ab0f29cae7dde3b4cba85d7bb94b4999708c'
PLAN = read(SPEC)
FILES = list(dict.fromkeys([*pv.FILES,pv.OUT,*ec.FILES,ec.OUT,SPEC,Path(__file__).resolve()]))
K = PLAN['metrics']
WINDOWS = PLAN['windows']
ACTIONS = ['first','second']
OUTCOMES = PLAN['quantities']
PAIRS = months(*PLAN['paired'])
DATES = months(*PLAN['first'])


def contract(m):
    """Contract expiring the month after the output target, irrespective of publication month."""
    q = months(m,str(int(m[:4])+1)+'-01')[1]
    return 'LC'+q[2:4]+q[5:]


def daily_windows(days,first,event):
    """One and two session crossings depending on whether the event falls on a trading date."""
    require(first<=event,'Announcement order')
    a = bisect_left(days,first[:10])-1
    left,right = bisect_left(days,event[:10])-1,bisect_right(days,event[:10])
    w = right-left
    require(1<=w<=2 and a-w-1>=0 and right+w+1<len(days),'Trading calendar')
    result = [(days[a-w-1],days[a-1]),(days[left],days[right]),(days[right+1],days[right+w+1])]
    require(days[a-1]<days[a]<first[:10] and days[left]<event[:10]<days[right] and
            all(days.index(v)-days.index(u)==w for u,v in result),'Matched control days')
    return dict(zip(WINDOWS,result,strict=True))


def stamp_windows(points,days,first,event):
    times = sorted(points)
    left = event+':00'
    right = (datetime.fromisoformat(event)+timedelta(minutes=6)).strftime('%Y-%m-%d %H:%M:%S')
    j,k = bisect_left(times,left)-1,bisect_left(times,right)
    require(0<=j<k<len(times),'Bar coverage')
    before,after = times[j],times[k]
    width = days.index(after[:10])-days.index(before[:10])
    a = bisect_left(days,first[:10])-1
    require(width in (0,1) and a>=width+1,'Bar calendar')
    prior = [days[a-1-width]+before[10:],days[a-1]+after[10:]]
    require(prior[0]<prior[1]<before<left<right<=after,'Bar comparison dates')
    return (before,after),tuple(prior) if all(t in points for t in prior) else None


def outlooks(base):
    parent = pv.validate(read(pv.OUT))
    home = base/'排产时点_20261220/预告版本/原件'
    full,common,archive = pv.inputs(base,home)
    require([{k:r[k] for k in parent['clock'][0]} for r in full]==parent['clock'],'Publication vintages')
    steel = mapped(pv.co.archived(base/'生产决策_20261220/Mysteel'),'month')
    primary = mapped(full,'month')
    pair = mapped(common,'month')
    require(list(pair)==PAIRS,'Paired sample')
    extra = mapped(read(pv.REF)['files'],'id')
    root = base/'生产决策_20261220/产量预期/核算/clock.csv'
    clock = mapped(rows(root,read(pv.sc.smm.OUT)['local_sha256']['clock.csv']),'month')
    local,records = [],[]
    for m in DATES:
        s = primary[m]
        d = 100*np.log(int(pv.sc.stamp(m)[-2:])/int(pv.sc.stamp(pv.sc.lag_month(m))[-2:]))
        announcements = []
        for v in archive:
            if v['month']==m:
                sha = clock[m]['sha256'] if v['code']=='monthly' else extra[v['code']]['sha256']
                announcements.append((v['issue'],'smm',100*pv.mid(v)-d,sha))
        require(min(announcements)[0]==s['first_at'],'Earliest publication')
        close(min(announcements)[2]+d,100*s['first'])
        origin_sha = clock[m]['actual_sha256']
        if m in ['2025-01','2025-02','2025-03']:
            code = {'2025-01':'103156523','2025-02':'103202896','2025-03':'103255856'}[m]
            require(extra[code]['published'][:16].replace('T',' ')==s['initial_at'],'Earlier initial')
            origin_sha = extra[code]['sha256']
        if m in pair:
            agency_row,q = steel[m],pair[m]
            require(agency_row['plan_reported']==q['steel_at'],'Mysteel date')
            announcements.append((agency_row['plan_reported'],'steel',100*q['steel']-d,agency_row['plan_sha256']))
        events = sorted(announcements)
        require(len(set(z[0] for z in events))==len(events),'Distinct publication times')
        for t,a,x,h in events:
            local.append(dict(month=m,source=a,stamp=t,daily=x,sha=h))
        start,agency,value,_ = events[0]
        rec = dict(month=m,contract=contract(m),calendar=d,first_at=start,smm_first=agency=='smm',first=value,
                   second_at='',second=None,previous=None,gap=None,current=None,within=False,
                   smm_at=s['initial_at'],smm=100*s['initial']-d,smm_sha=origin_sha,
                   steel_at='',steel=None,original=None,steel_sha='',expanded=None,events=[v[0] for v in events])
        if m in pair:
            t,_,other,_ = next(v for v in events if v[1]!=agency)
            old = max(v for v in events if v[0]<t)[2]
            require(start<t<min(s['initial_at'],agency_row['reported']),'Outcome timing')
            close(value+d,100*q['early'])
            close(other+d,100*q['other'])
            rec.update(second_at=t,second=other,previous=old,gap=other-value,current=other-old,
                       within=start[:7]==t[:7]==m,steel_at=agency_row['reported'],steel=100*q['survey']-d,
                       original=100*q['original']-d,steel_sha=agency_row['sha256'],expanded=q['expanded'])
        records.append(rec)
    return records,local


def tape(base,folder):
    name = '期货与报价/source_hashes.csv'
    ref = read(ec.st.SUP)['tables_read_or_catalogued'][name]
    root = base/'第一阶段_产业依据与方程检验/研究复核/缺口补采_20261217'
    files = ec.st.ca.keymap(rows(root/name,ref),'contract','frequency')
    def load(code):
        info = files[code,'5min']
        path = folder/(code+'.csv')
        require(path.name==info['filename'] and path.stat().st_size==int(info['bytes']),'Bar source')
        pts = {}
        for r in rows(path,info['sha256']):
            t = r['date']
            require(t not in pts and r['StockID'].upper()==code and float(r['vol'])>=0,'Five-minute trace')
            if float(r['vol'])>0:
                pts[t] = float(r['close'])
                require(pts[t]>0,'Traded close')
        require(list(pts)==sorted(pts),'Ordered bars')
        return pts,info['sha256']
    return load


def change(x,y):
    require(x>0 and y>0,'Positive prices')
    return float(100*np.log(y/x))


def attach(records,src,load):
    main,spot,bars,_,_,counts = src
    require(counts==ec.validate(read(ec.OUT))['counts'],'Verified contract archive')
    expiry = {z['contract']:z['end'] for z in main}
    daily,ticks = [],[]
    days = sorted(spot)
    for row in records:
        code = row['contract']
        points,sha = load(code)
        for action in ACTIONS:
            event,first = row[action+'_at'],row['first_at']
            if not event:
                continue
            other = [t for t in row['events'] if t!=event]
            out = dict(month=row['month'],contract=code,event=event,action=action,expiry=expiry[code])
            windows = daily_windows(days,first,event)
            r = {}
            ceiling = min(v for v in [row['smm_at'],row['steel_at']] if v)
            for w,(a,b) in windows.items():
                require(a<b<min(expiry[code],ceiling[:10]),'Event before expiry and result')
                z = []
                for k,d in enumerate((a,b)):
                    obs = bars[code,d]
                    x = float(obs['close_price'])
                    require(obs['expiry_rule_proxy']==expiry[code] and float(obs['volume'])>0 and
                            0<float(obs['low_price'])<=x<=float(obs['high_price']),'Settlement calendar')
                    z.append([spot[d],x])
                    out.update({w+'_date'+str(k):d,w+'_spot'+str(k):spot[d],w+'_future'+str(k):x})
                s,u = [change(v,h) for v,h in zip(*z,strict=True)]
                close(u-s,change(z[0][1]/z[0][0],z[1][1]/z[1][0]),1.e-10)
                out.update({w+'_'+k:p for k,p in zip(K,[s,u,u-s],strict=True)})
                out[w+'_other'] = sum(a<=t[:10]<=b for t in other)
                r[w] = np.array([s,u,u-s])
            a,b = windows['cross']
            clean = not out['cross_other'] and (action=='first' or a>first[:10])
            out.update(separate=clean,steps=days.index(b)-days.index(a))
            daily.append(out)
            interval,ref = stamp_windows(points,days,first,event)
            u,v = interval
            require(v[:10]<min(expiry[code],ceiling[:10]),'Bar outcome timing')
            release = any(u<=t+':59' and t+':00'<=v for t in other)
            separate = not release and (action=='first' or first+':59'<u)
            bar = change(points[u],points[v])
            placebo = change(*(points[t] for t in ref)) if ref else None
            ticks.append(dict(month=row['month'],contract=code,event=event,action=action,sha=sha,
                              before=u,after=v,old=points[u],new=points[v],cross=bar,
                              pre0=ref[0] if ref else '',pre1=ref[1] if ref else '',
                              control0=points[ref[0]] if ref else None,control1=points[ref[1]] if ref else None,
                              lead=placebo,other=release,separate=separate))
            r.update(delta=r['cross']-r['lead'],bar=bar,control=placebo,clean=clean,isolated=separate)
            row[action+'_clock'] = r
    # Within each design neither reused price endpoints nor intersecting event days are allowed.
    for action in ACTIONS:
        d = [x for x in daily if x['action']==action]
        q = [x for x in ticks if x['action']==action]
        require(all(left['after_date1']<right['lead_date0'] for left,right in zip(d,d[1:])),
                'Monthly daily overlap')
        require(all(left['after']<(right['pre0'] or right['before']) for left,right in zip(q,q[1:])),
                'Monthly bar overlap')
    return daily,ticks


def score(x,y,controls=None):
    x,y = np.asarray(x,float),np.asarray(y,float)
    n = len(x)
    require(x.shape==y.shape==(n,) and np.isfinite([x,y]).all(),'Observations')
    values = np.column_stack([x,y])
    def metric(a,z):
        if z is None:
            u = a-a.mean(0)
        else:
            z = np.column_stack([np.ones(len(z)),z])
            if np.linalg.matrix_rank(z)<z.shape[1] or len(z)-z.shape[1]<4:
                return None
            u = a-z@np.linalg.lstsq(z,a,rcond=None)[0]
        norm = np.linalg.norm(u,axis=0)
        if min(norm)<1e-10:
            return None
        return float(u[:,0]@u[:,1]/np.prod(norm))
    out = dict(n=n,r=None,rank=None,leave=None,deleted=0)
    if n<4:
        return out
    out['r'] = metric(values,controls)
    if controls is None:
        out['rank'] = metric(rankdata(values,axis=0),None)
    drop = []
    if n>=5:
        for j in range(n):
            keep = np.arange(n)!=j
            r = metric(values[keep],controls[keep] if controls is not None else None)
            if r is not None:
                drop.append(r)
    if drop:
        out.update(leave=[min(drop),max(drop)],deleted=len(drop))
    return out


def swaps(x,order,delta):
    """Within-month event-control swaps. Common signs preserve price dependence across legs."""
    x,order,delta = np.array(x,float),np.array(order,bool),np.array(delta,float)
    require(x.shape==order.shape==(len(delta),) and delta.ndim==2 and
            4<=len(x)<=len(PAIRS) and np.isfinite(delta).all(),'Swap design')
    for mask in [order,~order]:
        if mask.any():
            x[mask] -= x[mask].mean()
    pieces = x[:,None]*delta
    weights = np.linalg.norm(pieces,axis=0)
    require(min(weights)>1.e-10,'Uninformative swap')
    trials = np.array(list(product([-1.,1.],repeat=len(x))))@pieces/weights
    observed = trials[-1]
    direct = (abs(trials)>=abs(observed)-1e-10).sum(0)
    maximum = np.max(abs(trials),axis=1)
    together = (maximum[:,None]>=abs(observed)-1e-10).sum(0)
    return dict(n=len(x),trials=len(trials),scores=observed.tolist(),tail=direct.tolist(),
                family=together.tolist(),max_tail=int((maximum>=max(abs(observed))-1e-10).sum()))


def research(records,kind):
    sample = records if kind=='first' else [r for r in records if r['second_at']]
    if kind=='within':
        sample = [r for r in sample if r['within']]
    first = kind=='first'
    action = 'first' if first else 'second'
    signal = 'gap' if kind=='within' else kind
    x = np.array([r[signal] for r in sample])
    order = np.array([r['smm_first'] for r in sample])
    older = np.array([r['previous'] if kind=='current' else r['first'] for r in sample])
    control = np.column_stack([older,order])
    values = [r[action+'_clock'] for r in sample]
    def report(y,keep=None):
        mask = np.ones(len(x),bool) if keep is None else keep
        a = x[mask]
        b = np.array(y,float)[mask]
        unadjusted = score(a,b)
        if not first:
            unadjusted['partial'] = score(a,b,control[mask])
        return unadjusted
    book = {key:report([r[key] for r in sample]) for key in (['smm'] if first else OUTCOMES)}
    clean = np.array([s['clean'] for s in values])
    isolated = np.array([s['isolated'] for s in values])
    matched = np.array([s['control'] is not None for s in values])
    daily = {w:np.stack([s[w] for s in values]) for w in [*WINDOWS,'delta']}
    bars = np.array([s['bar'] for s in values])
    difference = bars-np.array([s['control'] for s in values],float)
    panels = {w:{k:report(data[:,j]) for j,k in enumerate(K)} for w,data in daily.items()}
    panels['separate'] = {k:report(daily['cross'][:,j],clean) for j,k in enumerate(K)}
    intraday = dict(cross=report(bars),separate=report(bars,isolated),
                    delta=report(difference,matched),both=report(difference,matched&isolated))
    ans = dict(n=len(sample),smm_first=int(order.sum()),quantity=book,daily=panels,bars=intraday)
    if kind=='gap':
        ans.update(swaps=swaps(x,order,daily['delta']),
                   stamp_swaps=swaps(x[matched],order[matched],difference[matched,None]))
    return ans


# Added after inspecting the scoped results. No replacement of the initial contrasts.
def archive_calendar(base,src,events):
    """All publication times retained, including repeats of an unchanged number in a new article."""
    schedule = {}
    def mark(stamp,agency,kind):
        schedule.setdefault((stamp,agency),set()).add(kind)
    for r in events:
        mark(r['stamp'],r['source'],'plan')
    for code,stamp,mirror in [
        ('103156523','2025-01-24 19:55',True),('103202896','2025-02-28 19:02',True),
        ('103255856','2025-03-31 17:50',False)]:
        item = mapped(read(pv.REF)['files'],'id')[code]
        require(item['published'][:16].replace('T',' ')==stamp and
                ((stamp,'smm') in schedule)==mirror,'Earlier title')
        mark(stamp,'smm','initial')
    lab = base/'生产决策_20261220'
    book = rows(lab/'产量预期/核算/clock.csv',read(pv.sc.smm.OUT)['local_sha256']['clock.csv'])
    for item in book:
        mark(item['release'],'smm','initial')
    for item in pv.co.archived(lab/'Mysteel'):
        mark(item['reported'],'steel','initial')
        mark(item['plan_reported'],'steel','plan')
    log,calendar = [],[]
    for z in src[0][1:]:
        m = z['day'][:7]
        left,right = [src[3][m][i] for i in (9,14)]
        require(z['day']==left and z['contract']==contract(m),'Chapter 107 calendar')
        entry = dict(month=m,contract=z['contract'],day10=left,day15=right)
        for item in ['plan','initial','either']:
            hits = [stamp for (stamp,agency),kinds in schedule.items() if item=='either' or item in kinds]
            entry[item] = sum(left+' 15:00'<t<=right+' 15:00' for t in hits)
            entry[item+'_dates'] = sum(left<=t[:10]<=right for t in hits)
        calendar.append(entry)
    for (stamp,source),kinds in sorted(schedule.items()):
        log.append(dict(stamp=stamp,source=source,roles='|'.join(sorted(kinds))))
    return calendar,log


def reorder(x,order,mat):
    """Compare to every reassignment of differences within the same lead agency.
    Reuse assignments for all price columns; no exchangeability claim.
    """
    from itertools import permutations
    order = np.asarray(order,bool)
    a,b = [np.flatnonzero(v) for v in (order,~order)]
    require(len(a)>1 and len(b)>1 and len(a)<=7 and len(b)<=7,'Small groups only')
    w = np.asarray(x,float).copy()
    y = np.array(mat,float,copy=True)
    for group in [a,b]:
        w[group] -= w[group].mean()
        y[group] -= y[group].mean(0)
    den = np.linalg.norm(w)*np.linalg.norm(y,axis=0)
    require(den.min()>1e-10,'Group variance')
    blocks = [w[np.array(list(permutations(group)))]@y[group] for group in (a,b)]
    scores = ((blocks[0][:,None,:]+blocks[1][None,:,:])/den).reshape(-1,y.shape[1])
    target = w@y/den
    require(max(abs(target-scores[0]))<1e-10,'Identity permutation')
    raw = (abs(scores)>=abs(target)-1e-10).sum(axis=0)
    joint = (abs(scores).max(axis=1)[:,None]>=abs(target)-1e-10).sum(axis=0)
    return dict(n=len(order),trials=len(scores),within=target.tolist(),tail=raw.tolist(),family=joint.tolist())


def followup(records):
    data = [r for r in records if r['second_at']]
    x = np.array([r['gap'] for r in data])
    order = np.array([r['smm_first'] for r in data])
    z = np.column_stack([order,[r['first'] for r in data],x])
    clocks = [r['second_clock'] for r in data]
    targets = {}
    for w in [*WINDOWS,'delta']:
        for j,k in enumerate(K):
            targets[w+'_'+k] = np.array([r[w][j] for r in clocks])
    targets['bar'] = np.array([r['bar'] for r in clocks])
    targets['bar_delta'] = np.array([r['bar']-r['control'] for r in clocks])
    matrix = np.column_stack(list(targets.values()))
    order_test = reorder(x,order,matrix)
    # Decompose association into between-agency-order and within-order parts.
    y = matrix-matrix.mean(0)
    u = x-x.mean()
    denom = np.linalg.norm(u)*np.linalg.norm(y,axis=0)
    all_terms = u@y/denom
    between = sum(u[m].sum()*y[m].mean(0) for m in (order,~order))/denom
    direct = {}
    for label in OUTCOMES:
        actual = np.array([r[label] for r in data])
        direct[label] = {key:score(actual,value,z) for key,value in targets.items()
                         if key.startswith('after_') or key.startswith('cross_')}
    return dict(keys=list(targets),order_test=order_test,between=between.tolist(),
                within=(all_terms-between).tolist(),outcomes=direct)


def check_extra(v):
    h = v['followup']
    p = h['order_test']
    require(p['trials']==120960 and p['n']==11 and len(h['keys'])==14 and
            len(set(h['keys']))==14 and list(h['outcomes'])==OUTCOMES,'Reassignment family')
    s = v['signals']['gap']
    for label,w,a,r,m,l in zip(h['keys'],h['within'],h['between'],p['within'],p['tail'],p['family'],strict=True):
        if label.startswith('bar'):
            row = s['bars']['cross' if label=='bar' else 'delta']
        else:
            key,market = label.split('_')
            row = s['daily'][key][market]
        close(w+a,row['r'],1.e-10)
        require(-1.00001<r<1.00001 and 1<=m<=l<=p['trials'],'Permutation score')
    for group in h['outcomes'].values():
        for obs in group.values():
            check_stats(obs,11)
    calendar = v['calendar']
    require([r['month'] for r in calendar]==months('2024-01','2025-08'),'Repricing months')
    for item in calendar:
        require(item['day10']<item['day15'] and item['contract']==contract(item['month']) and
                item['day10'][:7]==item['day15'][:7]==item['month'],'Same contract')
        for key in ('plan','initial','either'):
            require(0<=item[key]<=item[key+'_dates'],'Intraday bounds')
        for k in ('','_dates'):
            a,b,c = (item[z+k] for z in ('plan','initial','either'))
            require(max(a,b)<=c<=a+b,'Distinct publication counts')


def bridge(records,src,daily,calendar):
    """Post-scope comparison. Use just contract prices for the early leg, spot for later legs."""
    trading = sorted(src[1])
    index = mapped(calendar,'month')
    timed = mapped([q for q in daily if q['action']=='second'],'month')
    table = []
    for r in records:
        if not r['second_at']:
            continue
        m = r['month']
        a,b = index[m]['day10'],index[m]['day15']
        observed = timed[m]
        c,end = r['contract'],observed['expiry']
        start = trading[trading.index(b)+1]
        early = trading[trading.index(end)-1]
        require(r['second_at'][:10]<a<b<start<early<end and observed['cross_date1']<=a,
                'Forecast precedes repricing')
        def value(d):
            v = src[2][c,d]
            p = float(v['close_price'])
            require(v['expiry_rule_proxy']==end and float(v['volume'])>0 and
                    0<float(v['low_price'])<=p<=float(v['high_price']),'Same active contract')
            return p
        f = change(value(a),value(b))
        s = change(src[1][a],src[1][b])
        table.append(dict(month=m,contract=c,anchor=a,update=b,end=end,start=start,early=early,
                          shared=observed['after_date1']>=a,overlap=observed['after_date1']>a,
                          first=r['first'],gap=r['gap'],order=int(r['smm_first']),
                          future=f,spot=s,premium=f-s,full=change(src[1][b],src[1][end]),
                          separated=change(src[1][start],src[1][early])))
    require(all(a['early']<b['anchor'] for a,b in zip(table,table[1:])), 'Disjoint interiors')
    def column(name):
        return np.array([r[name] for r in table])
    x = column('gap')
    controls = np.column_stack([column('first'),column('order')])
    rates = {}
    for name in [*K,'full','separated']:
        y = column(name)
        rates[name] = dict(raw=score(x,y),adjusted=score(x,y,controls))
    # Fixed-denominator orthogonal decomposition after removing intercept, first outlook and source.
    z = np.column_stack([np.ones(len(x)),controls])
    legs = {}
    for key in ['full','separated']:
        rows0 = np.column_stack([x,column('future'),column(key)])
        u,a,b = (rows0-z@np.linalg.lstsq(z,rows0,rcond=None)[0]).T
        rel = (u@a)*(u@b)/((u@u)*np.linalg.norm(a)*np.linalg.norm(b))
        rem1 = a-u*(u@a)/(u@u)
        rem2 = b-u*(u@b)/(u@u)
        legs[key] = dict(raw=score(column('future'),column(key)),
                         adjusted=score(column('future'),column(key),controls),
                         common=float(rel),left=float(rem1@rem2/(np.linalg.norm(a)*np.linalg.norm(b))))
    return dict(shared=int(column('shared').sum()),overlap=int(column('overlap').sum()),
                rates=rates,legs=legs),table


def check_bridge(data):
    require(0<=data['overlap']<=data['shared']<=len(PAIRS) and
            list(data['rates'])==[*K,'full','separated'] and list(data['legs'])==['full','separated'],
            'Paired repricing calendar')
    for block in [*data['rates'].values(),*data['legs'].values()]:
        check_stats(block['raw'],len(PAIRS))
        check_stats(block['adjusted'],len(PAIRS),aux=True)
    for tag,leg in data['legs'].items():
        close(leg['common']+leg['left'],leg['adjusted']['r'],1e-10)
        close(leg['common'],data['rates'][tag]['adjusted']['r']*
              data['rates']['future']['adjusted']['r'],1e-10)


def check_stats(r,n,partial=False,aux=False):
    require(r['n']==n and 0<=r['deleted']<=n and
            (r['deleted']==0)==(r['leave'] is None),'Observation count')
    for key in ['r','rank']:
        if r[key] is not None:
            require(n>=4 and -1-1e-11<=r[key]<=1+1e-11,'Correlation')
    if r['leave'] is not None:
        a,b = r['leave']
        require(n>=5 and -1-1e-11<=a<=b<=1+1e-11,'Delete-one support')
    if aux:
        require(r['rank'] is None and (n>=7 or r['r'] is None) and
                (n>=8 or r['deleted']==0),'Partial support')
    require(('partial' in r)==partial,'Residual score')
    if partial:
        check_stats(r['partial'],n,False,True)


def check_swaps(sw,n,k):
    require(sw['n']==n and sw['trials']==2**n and
            all(len(sw[t])==k for t in ['scores','tail','family']),'Conditional swaps')
    for a,b,c in zip(sw['scores'],sw['tail'],sw['family'],strict=True):
        require(abs(a)<=np.sqrt(n)+1e-10 and 2<=b<=c<=2**n and not b%2 and not c%2,'Swap ranks')
    require(min(sw['family'])==sw['max_tail'],'Maximum comparison')


def validate(v):
    check_hashes(v,FILES)
    require(digest(SPEC,True)==SCOPE_HASH and v['scope']==SCOPE_HASH and
            v['source']==ec.validate(read(ec.OUT))['counts'],'Pre-scoped design')
    publication = pv.validate(read(pv.OUT))
    panel = v['signals']
    clocks = v['events']
    require(list(panel)==list(PLAN['signals']) and
            [r['month'] for r in clocks if r['action']=='first']==DATES and
            [r['month'] for r in clocks if r['action']=='second']==PAIRS,'Coverage')
    checked = mapped(publication['clock'],'month')
    for row in clocks:
        m = row['month']
        require(row['contract']==contract(m) and min(row['first_at'],row['stamp'])==row['first_at']
                and row['stamp']<row['release']<=checked[m]['initial_at']
                and row['first_at']<=checked[m]['first_at']
                and row['steps'] in (1,2) and (row['action']=='first')==(row['stamp']==row['first_at'])
                and row['action'] in ACTIONS and row['other']>=0 and
                (not row['separate'] or not row['other']),'Event calendar')
    for signal,data in panel.items():
        first = signal=='first'
        calendar = [r for r in clocks if r['action']==('first' if first else 'second')
                    and (signal!='within' or r['month']==r['first_at'][:7]==r['stamp'][:7])]
        n = len(calendar)
        require(data['n']==n and data['smm_first']==sum(r['smm_first'] for r in calendar)
                and list(data['quantity'])==(['smm'] if first else OUTCOMES),'Numbers by agency')
        for row in data['quantity'].values():
            check_stats(row,n,not first)
        require(list(data['daily'])==[*WINDOWS,'delta','separate'],'Session comparison')
        for w,items in data['daily'].items():
            require(list(items)==K,'Market columns')
            for r in items.values():
                check_stats(r,sum(t['separate'] for t in calendar) if w=='separate' else n,not first)
        for key,count in [('cross',n),('delta',sum(t['matched'] for t in calendar)),
                          ('separate',sum(t['isolated'] for t in calendar)),
                          ('both',sum(t['isolated'] and t['matched'] for t in calendar))]:
            check_stats(data['bars'][key],count,not first)
    require(panel['first']['n']==16 and panel['gap']['n']==11 and panel['within']['n']==8 and
            panel['gap']['bars']['separate']['n']==10 and panel['gap']['daily']['separate']['future']['n']==4,
            'Historical timing support')
    main = panel['gap']
    check_swaps(main['swaps'],len(PAIRS),3)
    check_swaps(main['stamp_swaps'],main['bars']['delta']['n'],1)
    check_extra(v)
    check_bridge(v['bridge'])
    return v


def run(base,book,bars,out):
    require(digest(SPEC,True)==SCOPE_HASH,'Scope has changed')
    private_directory(out)
    records,versions = outlooks(base)
    src = ec.source(base,book)
    daily,ticks = attach(records,src,tape(base,bars))
    public = []
    lookup = mapped(records,'month')
    for a,b in zip(daily,ticks,strict=True):
        m = a['month']
        r = lookup[m]
        require(m==b['month'] and a['event']==b['event'],'Two calendars')
        public.append(dict(month=m,contract=a['contract'],action=a['action'],stamp=a['event'],
                           first_at=r['first_at'],smm_first=r['smm_first'],
                           release=min(t for t in [r['steel_at'],r['smm_at']] if t),
                           steps=a['steps'],other=a['cross_other'],separate=a['separate'],
                           isolated=b['separate'],matched=b['lead'] is not None))
    metadata = [{k:v for k,v in r.items() if k not in ('events','first_clock','second_clock')}
                for r in records]
    calendar,announcements = archive_calendar(base,src,versions)
    link,reprice = bridge(records,src,daily,calendar)
    result = dict(bridge=link,calendar=calendar,followup=followup(records),scope=SCOPE_HASH,sha256_lf=fingerprints(FILES),source=src[-1],events=public,
                  signals={s:research(records,s) for s in PLAN['signals']})
    return finish(out,validate(result),{'quantities.csv':metadata,'versions.csv':versions,
                                        'markets.csv':daily,'minutes.csv':ticks,'calendar.csv':announcements,
                                        'repricing.csv':reprice})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['base','book','bars','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.book,args.bars,args.out)
    if args.publish:
        write_json(OUT,result)
