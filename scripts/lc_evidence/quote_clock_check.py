"""Predefined clocks for the same-day LC comparison, including fixed residual sessions."""
import argparse
from hashlib import sha256
import json
import re
from pathlib import Path

import numpy as np

from . import quote_split as q
from .record import (ROOT,VERIFY,check_hashes,close,digest,fingerprints,finish,months,
                     private_directory,read,require,write_json)

DOC = ROOT/'docs/241_lc_quote_clock_check.md'
OUT = VERIFY/'lc_evidence_quote_clock_check_20261225.json'
FILES = [*q.FILES,q.OUT,Path(__file__).resolve()]
WINS = {k:v for k,v in q.PLAN['windows'].items() if k!='bridge'}
WINS.update(late=['2025-10','2026-06'],all=['2024-06','2026-06'])
PLAN = dict(protocol='ddbe9ff651fb23616624a050a3c88bc07ffdce71824cd51c20b6002d7c37d0a1',
            ranks=list(range(1,16)),sessions=[16,20,24],windows=WINS,futures=q.PLAN['futures'],
            pairs=[5,10],groups=[[1,5],[6,10],[11,15]],min_n=3,followup='Day 9 to 10 repricing after rank check. Calendar versus nearby last bar, fixed X10.',
            offsets=[-2,-1,0,1,2],
            end=q.PLAN['last_spot'],supplement='Verify final sessions via full archive dates. Add LC2607 on June 15 and 16 for event only.',
            scope='Follow-up to 240. Spot cutoff remains June 12. No forecasting or tuning.')
PARTS = ('new_spot','previous_spot','future','denominator')


def check_source():
    protocol = DOC.read_text(encoding='utf8').split('<!-- protocol end -->')[0].rstrip()+'\n'
    require(sha256(protocol.encode()).hexdigest()==PLAN['protocol'],'Clock rule')
    audit = q.validate(read(q.OUT))
    require(q.M==months('2024-05','2026-06') and q.PLAN['last_spot']=='2026-06-12' and
            q.PLAN['dates']==[10,5,15] and PLAN['futures']==['close','settlement'],'Price support')
    return audit


def repricing(info,current,previous,quote,far=False):
    """Use the same LC month for both futures prices. No expiry roll in this return."""
    cal,spot,cpi,codes,data = info
    t,p = current[:7],previous[:7]
    expiry_key = str(np.datetime64(t,'M')+int(far))
    if expiry_key not in codes:
        return None
    code = codes[expiry_key]
    if any(d not in spot or (code,d) not in data or d>PLAN['end'] for d in (current,previous)):
        return None
    require(current in cal[t] and previous in cal[p] and str(np.datetime64(p,'M')+1)==t and
            code=='LC'+str(np.datetime64(t,'M')+1+int(far))[2:].replace('-',''),'Dates and contract')
    f0,f1 = [q.lo.quote(data[code,d]) for d in (previous,current)]
    j = int(quote=='settlement')
    return dict(month=t,previous=previous,current=current,contract=code,old_spot=np.log(spot[previous]),
                spot=np.log(spot[current]),old_future=np.log(f0[j]),future=np.log(f1[j]),
                inflation=np.log(cpi[t]/cpi[p]),range_ok=bool(f0[2] and f1[2]))


def make_panel(info,quote):
    cal,_,_,codes,data = info
    d_all = sorted(d for t in q.M for d in cal[t] if d<=PLAN['end'])
    rank,far,remaining = {},{},{}
    exits = {}
    for t in q.M:
        # The input filter censors both series in mid-June. Supplement below verifies the full file.
        maturity = str(np.datetime64(t,'M')+1)
        if maturity>=PLAN['end'][:7]:
            exits[t] = None
            continue
        d = max(day for code,day in data if code==codes[t])
        require(d[:7]==maturity and d in d_all,'Last in-month bar')
        exits[t] = d_all.index(d)
    for r in PLAN['ranks']:
        rank[r],far[r] = {},{}
        original = q.series(info,r,quote,True)
        for p,t,up in zip(q.M[:-1],q.M[1:],original,strict=True):
            if 'missing' in up:
                rank[r][t] = None
                if r in PLAN['pairs']:
                    far[r][t] = None
                continue
            now,prior = cal[t][r-1],cal[p][r-1]
            a = repricing(info,now,prior,quote)
            require(a and up['day']==now and up['prev']==prior and up['contract']==a['contract'],
                    'Common calendar')
            for key,num in [('basis',a['future']-a['spot']),
                            ('spot',a['spot']-a['old_spot']-a['inflation']),
                            ('same_return',a['future']-a['old_future']-a['inflation'])]:
                close(up[key],num,1.e-13)
            rank[r][t] = a
            if r in PLAN['pairs']:
                far[r][t] = repricing(info,now,prior,quote,True)
    for h in PLAN['sessions']:
        fixed = {}
        for t in q.M:
            endpoint = exits[t]
            if endpoint is not None and endpoint>=h and d_all[endpoint-h][:7]==t:
                fixed[t] = d_all[endpoint-h]
        remaining[h] = {t:repricing(info,fixed[t],fixed[p],quote)
                        if t in fixed and p in fixed else None for p,t in zip(q.M,q.M[1:])}
    end_rank = {t:cal[t].index(d_all[exits[p]])+1 for p,t in zip(q.M,q.M[1:]) if exits[p] is not None}
    return rank,far,remaining,end_rank


def usable(dates,entries):
    return [t for t in dates if all(a.get(t) is not None for a in entries)]


def arrays(group,dates):
    """Monthly growth, spread, fixed-month return, current and preceding log levels."""
    arr = np.asarray([[group[t][k] for t in dates] for k in
                      ['spot','old_spot','future','old_future','inflation']])
    s,o,f,g,j = arr
    return np.stack([s-o-j,f-s,f-g-j,s,o,f])


def regression(x,y):
    u,v = x-x.mean(),y-y.mean()
    require(np.linalg.norm(u)>1.e-10 and np.linalg.norm(v)>1.e-10,'Zero variation')
    return float((u@v)/(np.linalg.norm(u)*np.linalg.norm(v))),float((u@v)/(u@u))


def summary(z):
    n = z.shape[1]
    if n<PLAN['min_n']:
        return dict(n=n)
    x,b,r = z[:3]
    corr,beta = regression(x,b)
    same,loading = regression(x,r)
    return dict(n=n,rho=corr,beta=beta,same_rho=same,same_beta=loading)


def contrast(A,B):
    """Centered covariance in percentage-point squared units and exact midpoint attribution."""
    n = A.shape[1]
    if n<PLAN['min_n']:
        return dict(n=n)
    x,b,_,s,o,f = A
    u,v,_,z,p,g = B
    ds,do,df = z-s,p-o,g-f
    np.testing.assert_allclose(np.stack([u-x,v-b]),[ds-do,df-ds],atol=1.e-13,rtol=0)
    mu,mv = .5*(x+u),.5*(b+v)
    cov = lambda a,h:float(1.e4*((a-a.mean())@(h-h.mean()))/(n-1))
    old,new = cov(x,b),cov(u,v)
    parts = [cov(ds,mv),-cov(do,mv),cov(mu,df),-cov(mu,ds)]
    close(new-old,sum(parts),1.e-11)
    a,c = regression(ds,df)
    return dict(n=n,before=old,after=new,change=new-old,within_rho=a,within_beta=c,
                **dict(zip(PARTS,parts,strict=True)))


def omissions(A,B,dates,raw):
    cases = []
    for m in months(str(np.datetime64(dates[0],'M')-int(raw)),dates[-1]):
        keep = [k for k,t in enumerate(dates) if t!=m and (not raw or str(np.datetime64(t,'M')-1)!=m)]
        if PLAN['min_n']<=len(keep)<len(dates):
            a,b = A[:,keep],B[:,keep]
            cases.append([summary(a)['rho'],summary(b)['rho'],contrast(a,b)['change']])
    if not cases:
        return dict(n=0)
    v = np.array(cases)
    return dict(n=len(v),minimum=v.min(0).tolist(),maximum=v.max(0).tolist(),
                orientations=[int(sum((np.sign(v[:,0])==a)&(np.sign(v[:,1])==b)))
                              for a,b in ((1,-1),(-1,1),(1,1),(-1,-1))])


def lag_check(old,new,dates):
    """Additional check after the preliminary day-10 contrast. Never change the conditioning date."""
    x,b = new[:2]
    previous = old[5]-new[3]
    df = new[5]-old[5]
    beta = regression(x,b)[1]
    base = regression(x,previous)[1]
    update = regression(x,df)[1]
    close(beta,base+update,1.e-11)
    r = dict(beta=beta,lagged_beta=base,daily_beta=update)
    for mode in ('pair','month'):
        cases = []
        for m in months(str(np.datetime64(dates[0],'M')-int(mode=='month')),dates[-1]):
            keep = [k for k,t in enumerate(dates) if t!=m and (mode=='pair' or str(np.datetime64(t,'M')-1)!=m)]
            if PLAN['min_n']<=len(keep)<len(dates):
                cases.append([regression(x[keep],z[keep])[0] for z in (previous,b,df)])
        a = np.array(cases)
        r[mode] = dict(n=len(a),minimum=a.min(0).tolist(),maximum=a.max(0).tolist(),
                       positive=(a>0).sum(0).tolist(),flip=int(sum(a[:,0]*a[:,1]<0)))
    return r


def last_bar(rank,end_rank,dates):
    """Recentred check on the current near expiry. Every price is for the NEXT contract."""
    use = [t for t in dates if t in end_rank and
           all(rank[r+o].get(t) and rank[r+o-1].get(t)
               for r in (10,end_rank[t]) for o in PLAN['offsets'])]
    same = [t for t in use if end_rank[t]==10]
    d = dict(n=len(use),same_date=len(same),different={t:end_rank[t] for t in use if t not in same})
    if len(use)<PLAN['min_n']:
        return d
    x = arrays(rank[10],use)[0]
    for name in ('calendar','event'):
        scores = []
        for offset in PLAN['offsets']:
            index = [offset+(10 if name=='calendar' else end_rank[t]) for t in use]
            dy = np.array([rank[j][t]['future']-rank[j-1][t]['future']
                           for t,j in zip(use,index,strict=True)])
            scores.append(regression(x,dy)[0])
        d[name] = scores
    return d


def clock(info,dates):
    rank,far,remaining,end_rank = info
    first = [rank[i] for i in range(1,11)]
    first15 = [rank[i] for i in range(1,16)]
    tri = [rank[i] for i in (5,10,15)]
    full = usable(dates,first)
    extended = usable(dates,first15)
    matched = usable(dates,tri)
    require(full==dates,'First ten common')
    daily = {str(j):summary(arrays(rank[j],usable(dates,[rank[j]]))) for j in PLAN['ranks']}
    common = [arrays(a,full) for a in first]
    days = [arrays(a,extended) for a in first15]
    A,B = common[4],common[9]
    result = dict(daily=daily,expiry=last_bar(rank,end_rank,dates),extended=[summary(v) for v in days],tri=[summary(arrays(a,matched)) for a in tri],
                  first_means=[summary(np.mean(common[k:k+5],axis=0)) for k in (0,5)],
                  extended_means=[summary(np.mean(days[k:k+5],axis=0)) for k in (0,5,10)],
                  covariance=contrast(A,B),drop_pair=omissions(A,B,full,False),
                  drop_month=omissions(A,B,full,True),timing={},
                  lag_checks={str(j):lag_check(common[j-2],common[j-1],full) for j in PLAN['pairs']})
    # Each contrast preserves the spot growth clock, the current month and the expiry.
    for key in ['same','lag_future','lag_spot','lag_both']:
        comparisons = []
        for old,new in zip(common,common[1:]):
            p = old[3] if key in ('lag_spot','lag_both') else new[3]
            f = old[5] if key in ('lag_future','lag_both') else new[5]
            comparisons.append(regression(new[0],f-p)[0])
        result['timing'][key] = comparisons
    across = usable(dates,[far[5],far[10]])
    result['tenor'] = []
    for j in PLAN['pairs']:
        left,right = arrays(rank[j],across),arrays(far[j],across)
        rec = dict(near=summary(left),far=summary(right))
        if len(across)>=PLAN['min_n']:
            rho,beta = regression(left[0],left[5]-right[5])
            close(beta,rec['near']['beta']-rec['far']['beta'],1.e-11)
            rec.update(curve_rho=rho,curve_beta=beta)
        result['tenor'].append(rec)
    common_h = usable(dates,list(remaining.values()))
    result['fixed'] = {str(h):dict(available=summary(arrays(a,usable(dates,[a]))),
                                    common=summary(arrays(a,common_h))) for h,a in remaining.items()}
    return result


def supplementary(base,info,panel,quote):
    """The June 12 filter in 240 applied to both series. Read later dates and two LC2607 bars."""
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    _,days,last = q.lo.sources(home)
    cal,_,_,codes,data = info
    rank,_,_,end_rank = panel
    rank = {j:dict(v) for j,v in rank.items()}
    month = q.M[-1]
    code = codes[month]
    before = codes[q.M[-2]]
    event = last[before]
    require((code,before,event,last[code])==('LC2607','LC2606','2026-06-12','2026-07-14')
            and cal[month][9]==event,'Sina last bar and calendar')
    path = home/'补采_期货'/'sina_lc2607.txt'
    packet = re.search(r'=\((\[.*\])\);',path.read_text(encoding='utf8'),re.S)
    extra = cal[month][10:12]
    bars = {r['d']:r for r in json.loads(packet.group(1)) if r['d'] in extra or r['d']==event}
    require(extra==['2026-06-15','2026-06-16'] and bars[event]==data[code,event],'June link')
    for j,d in enumerate(extra,11):
        bar = q.lo.quote(bars[d])
        require(rank[j][month] is None and bar[2],'Futures-only extension')
        rank[j][month] = dict(future=np.log(bar[int(quote=='settlement')]))
    expanded = dict(end_rank,**{month:10})
    events = {k:last_bar(rank,expanded,months(*scope)) for k,scope in WINS.items()}
    fixed,tape = {},[]
    for h in PLAN['sessions']:
        chosen = {}
        for t in q.M:
            full = last[codes[t]]
            d = days[days.index(full)-h]
            if d[:7]==t and d<=PLAN['end']:
                chosen[t] = d
        fixed[h] = {t:repricing(info,chosen[t],chosen[p],quote)
                    if t in chosen and p in chosen else None for p,t in zip(q.M,q.M[1:])}
        for t,r in fixed[h].items():
            if r:
                tape.append(dict(quote=quote,kind='archive',key=h,**r))
    report = dict(contract=code,dates=extra,terminal=[event,last[code]],events=events,
                  missing={str(h):[t for t,z in tab.items() if not z] for h,tab in fixed.items()},fixed={})
    for name,scope in WINS.items():
        dates = months(*scope)
        common = usable(dates,list(fixed.values()))
        report['fixed'][name] = {str(h):dict(available=summary(arrays(a,usable(dates,[a]))),
                                             common=summary(arrays(a,common))) for h,a in fixed.items()}
    return report,tape


def validate(v):
    check_hashes(v,FILES)
    reference = check_source()
    require(v['plan']==PLAN and set(v['quotes'])==set(PLAN['futures']) and
            len(v['local_sha256']['links.csv'])==64,'Scope')
    coverage = v['coverage']
    require(len(coverage)==20 and all(not coverage['rank_'+str(i)]['missing'] for i in range(1,11))
            and coverage['rank_15']['missing']==['2026-02','2026-03','2026-06'] and
            coverage['far_5']['missing']==coverage['far_10']['missing']==['2026-06'] and
            coverage['rank_7']['flags']==coverage['fixed_24']['flags']==['2025-08','2025-09'],
            'Joint observation coverage')
    for quote,cases in v['quotes'].items():
        require(list(cases)==list(WINS),'Windows')
        extended = v['supplement'][quote]
        require(extended['terminal']==['2026-06-12','2026-07-14'] and
                extended['dates']==['2026-06-15','2026-06-16'] and
                extended['events']['late']['same_date']==8 and
                extended['events']['late']['n']==9,'Dates beyond spot cutoff')
        for name,(start,end) in WINS.items():
            a = cases[name]
            n = len(months(start,end))
            require(list(a['daily'])==[str(j) for j in PLAN['ranks']] and
                    all(a['daily'][str(i)]['n']==n for i in range(1,11)) and
                    len(a['extended'])==15 and len(a['tri'])==3 and
                    all(len(y)==9 for y in a['timing'].values()),'Calendar coverage')
            for j,z in enumerate(a['timing']['same'],2):
                close(z,a['daily'][str(j)]['rho'],1.e-11)
            for j in (5,10,15):
                r = next(t for t in reference['cases'] if t['quote']==quote and t['rank']==j and t['real'])
                x = a['daily'][str(j)]
                if name in q.PLAN['windows']:
                    require(r[name]['available']==x['n'],'Published support')
                    if x['n']>=3:
                        for k,key in [('rho','correlation'),('beta','beta'),('same_beta','same_return')]:
                            close(x[k],r[name]['full'][key],1.e-10)
            for j,checks in a['lag_checks'].items():
                close(checks['beta'],a['daily'][j]['beta'],1.e-11)
                close(checks['beta'],checks['lagged_beta']+checks['daily_beta'],1.e-11)
                for label in ('pair','month'):
                    part = checks[label]
                    require(part['n']==a['drop_'+label]['n'] and 0<=part['flip']<=part['n'] and
                            all(0<=k<=part['n'] for k in part['positive']),'Timing sensitivity')
            require(len(a['extended_means'])==3 and len(a['first_means'])==2 and
                    len({r['n'] for r in a['extended']+a['extended_means']+a['tri']})==1 and
                    all(r['n']==n for r in a['first_means']) and
                    all(sum(a[k]['orientations'])==a[k]['n'] for k in ('drop_pair','drop_month')),
                    'Matched clocks')
            event = a['expiry']
            require(event['n']==event['same_date']+len(event['different']) and
                    event['n']==n-int(end=='2026-06') and
                    len(event['calendar'])==len(event['event'])==len(PLAN['offsets']) and
                    (event['different'] or event['calendar']==event['event']),'Nearby last bar')
            c = a['covariance']
            close(c['after']-c['before'],c['change'],1.e-11)
            close(sum(c[k] for k in PARTS),c['change'],1.e-11)
            for r in a['tenor']:
                if r['near']['n']>=3:
                    close(r['near']['beta']-r['far']['beta'],r['curve_beta'],1.e-11)
    return v


def run(base,book,out,publish=False):
    private_directory(out)
    check_source()
    info = q.inputs(base,book)
    tables = []
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),quotes={},coverage={},supplement={})
    for quote in PLAN['futures']:
        panel = make_panel(info,quote)
        v['quotes'][quote] = {name:clock(panel,months(*scope)) for name,scope in WINS.items()}
        v['supplement'][quote],tape = supplementary(base,info,panel,quote)
        tables.extend(tape)
        for kind,group in zip(('rank','far','fixed'),panel[:3],strict=True):
            for key,history in group.items():
                if history:
                    missing = [t for t,r in history.items() if r is None]
                    flags = [t for t,r in history.items() if r and not r['range_ok']]
                    label = kind+'_'+str(key)
                    if quote=='close':
                        v['coverage'][label] = dict(missing=missing,flags=flags)
                    else:
                        require(v['coverage'][label]==dict(missing=missing,flags=flags),'Matched daily support')
                    tables.extend(dict(quote=quote,kind=kind,key=key,**r) for r in history.values() if r)
    report = finish(out,v,{'links.csv':tables})
    validate(report)
    if publish:
        write_json(OUT,report)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for k in ('base','book','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    run(args.base,args.book,args.out,args.publish)
