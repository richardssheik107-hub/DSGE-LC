"""LC 229. Do lagged factory stocks covary with dated production outlook misses?"""
import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np

from . import plan_vintages as pv, plant_coverage as pc, outlook_levels as ol
from .record import (VERIFY, check_hashes, close, doc, fingerprints, finish, mapped, months,
                     private_directory, read, require, write_json)

OUT = VERIFY/'lc_evidence_plan_error_20261224.json'
FILES = list(dict.fromkeys([*pv.FILES, *pc.FILES, *ol.FILES, pv.OUT, ol.OUT, pc.OUT,
                            doc('intake'), Path(__file__).resolve()]))
lag = pv.sc.lag_month
FULL = months('2023-08','2025-03')
STEEL = months('2024-07','2025-08')
SHARED = sorted(set(FULL) & set(STEEL))
TONNES = [m for m in FULL if m<='2024-07' and m!='2024-06']
PLAN = dict(smm=FULL, steel=STEEL, joint=SHARED, physical=TONNES,
            signal='Smelter (last weekly label in month) or producer (monthly page).',
            target='First published growth less earliest quantitative forecast, arithmetic changes.',
            weights='Covariance scaled by stock and realized production growth sds. Not a regression coefficient.',
            omissions='Drop a pair, or all pairs touching one/three source months t-2..t (tail: t-1..t).',
            tail='Added after the penultimate label diagnostic. Check four consecutive survey intervals, newest first.',
            chronology='Displayed timestamps only. The weekly workbook does not date release vintages.',
            controls='Retrospective linear projection on preceding same-source error and current plan.',
            audit='Ex post exploration after observing the 14-month steel result. No fitting or order data.')


def centered(a):
    return a-np.mean(a)


def score(x,q,u):
    a,b = centered(x),centered(q)
    scale = np.linalg.norm(a)*np.linalg.norm(b)
    require(scale>1.e-14 and np.isfinite(u).all(),'Flat or missing panel')
    return float(a@centered(u)/scale)


def omit(t,x,q,u,count,tail=False):
    # Remove target pairs as formed. A raw month can touch three adjacent target rows.
    grid = months(lag(t[0]) if tail else lag(lag(t[0])),t[-1])
    support = [{lag(m),m} if tail else {lag(lag(m)),lag(m),m} for m in t]
    parts = []
    for i,m in enumerate(t if count==0 else grid[:len(grid)-count+1]):
        keep = (np.arange(len(t))!=i if not count else
                np.array([s.isdisjoint(grid[i:i+count]) for s in support]))
        require(keep.sum()>=4,'Insufficient common rows')
        parts.append(dict(start=m,n=int(keep.sum()),value=score(x[keep],q[keep],u[keep])))
    low=min(parts,key=lambda r:r['value'])
    high=max(parts,key=lambda r:r['value'])
    return dict(low=low, high=high, nonnegative=sum(r['value']>=0 for r in parts), total=len(parts))


def profile(panel):
    t=[r['month'] for r in panel]
    require(t==sorted(set(t)) and len(t)>=9,'Support or duplicate')
    def col(k):
        return np.array([r[k] for r in panel],float)
    x,current,q,f,lo,hi = map(col,('prior','current','q','f','lo','hi'))
    u=q-f
    main=score(x,q,u)
    tail='tail' in panel[0]['case']
    r=float(np.corrcoef(x,u)[0,1])
    sd=float(np.std(u)/np.std(q))
    close(main,r*sd,1.e-12)
    w=centered(x)/(np.linalg.norm(centered(x))*np.linalg.norm(centered(q)))
    require(np.all(lo<=u+1.e-12) and np.all(u<=hi+1.e-12),'Announcement bounds')
    res=dict(n=len(t),lag=main,current=score(current,q,u),raw_corr=r,relative=sd,
             bound=pv.sc.smm.linear_range(w,lo,hi),pair=omit(t,x,q,u,0,tail),
             raw_month=omit(t,x,q,u,1,tail),quarter=omit(t,x,q,u,3,tail))
    if all(v['prev_error'] is not None for v in panel):
        prior=col('prev_error')
        res['lagged']=dict(stock_old_error=float(np.corrcoef(x,prior)[0,1]),
                           error_persistence=float(np.corrcoef(prior,u)[0,1]))
        for key,z in [('old',prior[:,None]),('old_plan',np.column_stack((prior,f)))]:
            z=z-z.mean(0)
            require(np.linalg.matrix_rank(z)==z.shape[1],'Degenerate controls')
            proj=z@np.linalg.lstsq(z,centered(u),rcond=None)[0]
            left=score(x,q,u-proj)
            close(main,left+score(x,q,proj),1.e-12)
            res['lagged'][key]=left
    return res


def tail_checks(records,weekly,labels):
    """Timing contrast, without interpolating skipped weeks or recoding the 6-day observation."""
    stamps=sorted(weekly)
    stock=np.array([float(weekly[t]['smelter_t']) for t in stamps])
    report={}
    for key in ('smm_tail','steel_tail'):
        panel=[r for r in records if r['case']==key]
        idx=np.array([stamps.index(labels[lag(r['month'])]) for r in panel])
        require(idx.min()>=4,'Four prior survey intervals')
        q,f=[np.array([r[k] for r in panel]) for k in ('q','f')]
        native=np.array([r['prior'] for r in panel])
        clock=[]
        for j in range(4):
            x=stock[idx-j]/stock[idx-j-1]-1
            gap=np.diff(np.array(stamps,dtype='datetime64[D]')).astype(int)[idx-j-1]
            if j==0:
                np.testing.assert_allclose(x,native,atol=1.e-13,rtol=0)
            clock.append(dict(rank=j+1,low_days=int(gap.min()),high_days=int(gap.max()),
                              correlation=float(np.corrcoef(x,q-f)[0,1]),lag=score(x,q,q-f)))
        outside=np.array([r['month'] not in SHARED for r in panel])
        report[key]=dict(intervals=clock,nonoverlap=int(outside.sum()),
                         outside_score=score(native[outside],q[outside],(q-f)[outside]))
    return report


def collect(base,book):
    # Reparse HTML, monthly stock charts and the weekly SMM workbook. Do not treat
    # the Mysteel production publication clock as an inventory timestamp.
    weekly,_,_,ctx=pc.from_book(base,book)
    mysteel,_=pc.publications(base)
    stamps={m:r['seen_label'] for m,r in read(pc.REF)['monthly'].items()}
    source,_,_=pv.inputs(base,base/'排产时点_20261220/预告版本/原件')
    smm=mapped(source,'month')
    physical,_,_=ol.inputs(base,base/'生产决策_20261220/产量预期')
    tonnes=mapped(physical,'month')
    steel=mapped(pv.co.archived(base/'生产决策_20261220/Mysteel'),'month')
    labels={t[:7]:t for t in sorted(weekly)}
    require(months(sorted(labels)[2],max(smm))==FULL and
            [m for m in FULL if m in tonnes]==TONNES and sorted(mysteel)[2:-1]==STEEL,
            'All supported dates')
    earlier={m:sorted(t for t in weekly if t.startswith(m))[-2] for m in labels}
    def levels(tags):
        return {m:float(weekly[t]['smelter_t']) for m,t in tags.items()}
    smelter=levels(labels)
    penultimate=levels(earlier)
    for m in sorted(set(FULL+STEEL)):
        k=lag(m)
        span=(np.datetime64(labels[k])-np.datetime64(earlier[k])).astype(int)
        require(span==(6 if k=='2025-04' else 7),'Gap between prior labels')
    for m in FULL:
        close(smelter[m],float(ctx[m]['smelter_t']))
        close(float(ctx[m]['lc_output_t'])/float(ctx[lag(m)]['lc_output_t']),np.exp(smm[m]['book']))
        require(labels[lag(m)]<smm[m]['first_at'][:10]<labels[m],'SMM label order')
    def first(m,k='first'):
        row=smm[m]
        return np.expm1(row['initial'])-np.expm1(row[k])
    def actual(m):
        row=steel[m]
        return (float(row['actual_t'])-float(row['planned_t']))/float(row['prior_t'])
    def days(m):
        return monthrange(*map(int,m.split('-')))[1]
    calendars=[]
    for m in FULL:
        old=lag(m)
        d=smm[m]
        calendars.append(dict(month=m,prior_tag=labels[old],current_tag=labels[m],earlier_tag=earlier[old],
                              first=d['first_at'],last=d['last_at'],actual=d['initial_at'],
                              prior_actual=smm[old]['initial_at'],tonnes=m in tonnes))
    records=[]
    def add(name,m,stock,q,f,old=None,interval=None,kind='ratio'):
        older,p=lag(lag(m)),lag(m)
        def growth(i,j):
            a,b=stock[i],stock[j]
            if kind=='tail':
                return a/penultimate[i]-1
            return {'ratio':a/b-1,'log':np.log(a/b),'level':a-b}[kind]
        lo,hi=interval if interval is not None else (q-f,q-f)
        records.append(dict(case=name,month=m,prior=growth(p,older),current=growth(m,p),
                            q=q,f=f,prev_error=old,lo=lo,hi=hi))
    for m in FULL:
        prev=lag(m)
        r=smm[m]
        q,f,last,book,lo,hi=map(np.expm1,[r[k] for k in ('initial','first','last','book','f_lo','f_hi')])
        old=first(prev)
        add('smm',m,smelter,q,f,old,(q-hi,q-lo))
        add('smm_last',m,smelter,q,last,first(prev,'last'))
        add('smm_book',m,smelter,book,f)
        add('smm_week',m,penultimate,q,f,old)
        add('smm_tail',m,smelter,q,f,old,kind='tail')
        add('smm_log',m,smelter,r['initial'],r['first'],kind='log')
        scale=days(prev)/days(m)
        add('smm_daily',m,smelter,(1+q)*scale-1,(1+f)*scale-1,old*days(lag(prev))/days(prev))
        if r['first_at'][:7]==m and r['initial_at'][:7]>m:
            add('smm_inside',m,smelter,q,f,old)
        if m in SHARED:
            add('smm_smm',m,smelter,q,f,old)
            add('smm_steel',m,mysteel,q,f,old)
            add('smm_tail9',m,smelter,q,f,old,kind='tail')
        if m in TONNES:
            v=tonnes[m]
            a,b,p=v['actual_t'],v['lag'],v['projected_t']
            close(q,v['printed_pct']/100,1.e-12)
            close(f,v['projected_pct']/100,1.e-12)
            require(v['compatible'] and not v['omitted'] and min(a,b,p)>0,'Quantity support')
            add('printed',m,smelter,q,f)
            add('tonnes',m,smelter,a/b-1,p/b-1)
            add('tonnes_log',m,smelter,np.log(a/b),np.log(p/b),
                interval=(v['quantity_gap_lo'],v['quantity_gap_hi']),kind='log')
            add('no_base',m,smelter,a-b,p-b,kind='level')
    late=[]
    for m in STEEL:
        r=steel[m]
        a,p,b=[float(r[k]) for k in ('actual_t','planned_t','prior_t')]
        prev=lag(m)
        close(b,float(steel[prev]['actual_t']))
        require(r['plan_reported'][:7]==m and r['reported']>r['plan_reported'],'Steel calendar')
        if max(stamps[prev],stamps[lag(prev)])>=r['plan_reported']:
            late.append(m)
        if m in SHARED:
            require(max(stamps[prev],stamps[lag(prev)])>smm[m]['first_at'],'Joint timing')
            add('steel_steel',m,mysteel,a/b-1,p/b-1,actual(prev))
            add('steel_smm',m,smelter,a/b-1,p/b-1,actual(prev))
            add('steel_tail9',m,smelter,a/b-1,p/b-1,actual(prev),kind='tail')
        add('steel_tail',m,smelter,a/b-1,p/b-1,actual(prev),kind='tail')
        add('steel',m,mysteel,a/b-1,p/b-1,actual(prev))
    timing=dict(earlier=[r['month'] for r in calendars if r['first'][:7]<r['month']],
                initial_by_end=[r['month'] for r in calendars if r['actual'][:7]==r['month']],
                prior_after=[r['month'] for r in calendars if r['prior_actual']>r['first']],
                simultaneous=sum(r['prior_actual']==r['first'] for r in calendars),
                steel_late=late)
    return records,calendars,timing,tail_checks(records,weekly,labels)


def summarize(records):
    panels={}
    for r in records:
        panels.setdefault(r['case'],[]).append(r)
    stats={k:profile(v) for k,v in panels.items()}
    # Keep printed production SD fixed to isolate base and rounding differences.
    def rates(key):
        return np.array([[r[k] for r in panels[key]] for k in ('prior','q','f')])
    x,q,f=rates('printed')
    h,a,p=rates('tonnes')
    np.testing.assert_array_equal(x,h)
    fixed=score(x,q,a-p)
    delta=score(x,q,(q-f)-(a-p))
    close(fixed+delta,stats['printed']['lag'],1.e-12)
    # (S/B-1) = (R/B-1)+(S-R)/B. The native last-week growth S/R-1
    # measures a different quantity and must not be added to the first term.
    x,q,f=rates('smm')
    recent,_,_=rates('smm_tail')
    early=(1+x)/(1+recent)-1
    w=centered(q-f)/(np.linalg.norm(centered(x))*np.linalg.norm(centered(q)))
    parts=[float(w@centered(z)) for z in (early,x-early)]
    close(sum(parts),stats['smm']['lag'],1.e-12)
    return stats,dict(physical=fixed,base_and_rounding=delta,before_tail=parts[0],tail=parts[1])


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and not v['estimation'],'Design')
    clock=v['clock']
    require(clock['earlier']==months('2025-01','2025-03') and
            clock['simultaneous']+len(clock['prior_after'])==20 and
            len(clock['steel_late'])==11,'Publication chronology')
    sizes=dict.fromkeys(('smm','smm_week','smm_log','smm_last','smm_book','smm_daily','smm_tail'),20)
    sizes.update(dict.fromkeys(('smm_smm','smm_steel','steel_steel','steel_smm','smm_tail9','steel_tail9'),9))
    sizes.update(dict.fromkeys(('printed','tonnes','tonnes_log','no_base'),11))
    sizes.update(steel=14,steel_tail=14,smm_inside=20-len(set(clock['earlier']+clock['initial_by_end'])))
    report=v['results']
    require(set(report)==set(sizes),'Missing comparisons')
    for k,n in sizes.items():
        r=report[k]
        close(r['lag'],r['relative']*r['raw_corr'],1.e-12)
        require(r['n']==n and r['bound'][0]-1.e-12<=r['lag']<=r['bound'][1]+1.e-12 and
                r['pair']['total']==n,'Timing, support or bounds')
        for name in ('pair','raw_month','quarter'):
            z=r[name]
            require(4<=min(z['low']['n'],z['high']['n']) and z['low']['value']<=z['high']['value']
                    and 0<=z['nonnegative']<=z['total'],'Omission checks')
    c=v['common']
    close(c['physical']+c['base_and_rounding'],report['printed']['lag'],1.e-12)
    close(c['before_tail']+c['tail'],report['smm']['lag'],1.e-12)
    for k,n in [('smm_tail',11),('steel_tail',5)]:
        tail=v['tail'][k]
        require(tail['nonoverlap']==n and [w['rank'] for w in tail['intervals']]==[1,2,3,4],
                'Calendar comparisons')
        close(tail['intervals'][0]['lag'],report[k]['lag'],1.e-12)
    return v


def run(base,book,out):
    private_directory(out)
    records,calendar,timing,tail=collect(base,book)
    stats,common=summarize(records)
    report=dict(plan=PLAN,sha256_lf=fingerprints(FILES),clock=timing,results=stats,
                common=common,tail=tail,estimation=False)
    return finish(out,validate(report),{'pairs.csv':records,'calendar.csv':calendar})


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for k in ('base','book','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args=cli.parse_args()
    v=run(args.base,args.book,args.out)
    if args.publish:
        write_json(OUT,v)
    for name,entry in v['results'].items():
        print(name,entry['n'],entry['lag'],entry['current'])
