"""Jan--Mar 2020 production. Evidence and sensitivity only. All 69 levels retained."""
import argparse
from calendar import monthrange
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from . import early_output_provenance as pv,lead_test_windows as w
from .record import (VERIFY,read,require,check_hashes,close,fingerprints,finish,private_directory)

FILES=[*w.FILES,w.OUT,*pv.FILES,Path(__file__).resolve()]
OUT=VERIFY/'lc_evidence_early_output_20261220.json'
m=w.m
DATES=m.PLAN['dates']
DAYS=np.array([monthrange(int(t[:4]),int(t[5:]))[1] for t in pv.MAIN])


def describe(p,q):
    stats={}
    for sub,(i,j) in zip(['early','late'],DATES,strict=True):
        a,b=np.diff(p[i:j]),np.diff(q[i:j])
        z=m.vector(a,b)
        r=m.shape(z)
        stats[sub]=dict(price_var=float(z[0]),var=float(z[1]),cov=float(z[2]),same=float(r[2]),p_lag=float(r[3]),
                        q_lag=float(r[4]),p_leads=float(r[5]),q_leads=float(r[6]))
    return dict(ratio=stats['late']['var']/stats['early']['var'],**stats)


def centered(x):
    return x-x.mean(axis=0)


def rounding(q,ranges):
    """All 2^k vertices for maximum SS and a supporting hyperplane for its minimum.

    Convexity is in log levels. A box of positive level intervals maps to a box.
    The minimizer need not be at a vertex. Ignore cumulative and growth
    restrictions to give the rounding explanation every opportunity.
    """
    k=len(ranges)
    require(q.shape==(69,) and 0<k<=12 and np.min(ranges[:,0]-ranges[:,1])>0,'Input box')
    ref=q[:34]
    lo,hi=(np.log(ranges[:,0]+sign*ranges[:,1])-ref[:k] for sign in [-1,1])
    y=centered(np.diff(ref))
    M=centered(np.diff(np.eye(len(ref))[:,:k],axis=0))
    corners=np.array(list(product([0,1],repeat=k)))
    V=lo+corners*(hi-lo)
    bound=np.sum((y+V@M.T)**2,axis=1)
    trial=lsq_linear(M,-y,bounds=(lo,hi),method='bvls',tol=1e-14)
    require(trial.success,'Rounding box projection')
    x=np.clip(trial.x,lo,hi)
    d=y+M@x
    upper=float(d@d)
    g=2*M.T@d
    lower=upper+float(g@np.where(g>=0,lo-x,hi-x))
    peak=float(max(bound))
    require(0<lower<=upper+1e-12 and upper<=min(bound)+1e-12 and upper-lower<1e-10,
            'Box certificate')
    actual_min=float(min(bound))
    scale=float(32*np.var(np.diff(q[34:]),ddof=1))
    return dict(dim=k,n=len(V),ratio_low=scale/peak,ratio_high=scale/lower,
                maximizing=scale/upper,corner_high=scale/actual_min,
                width=upper-lower,book_in_box=bool(np.all((lo<=1e-10)&(hi>=-1e-10))))


def pulse(p,q,idx):
    """Project demeaned growth onto fixed log-level pulses in one window."""
    D=np.diff(np.eye(len(q)),axis=0)
    M=centered(D[:,idx])
    p0,q0=centered(np.diff(p)),centered(np.diff(q))
    coeff,_,rank,_=np.linalg.lstsq(M,q0,rcond=None)
    require(rank==len(idx),'Pulse span')
    event=M@coeff
    residual=q0-event
    close(float(residual@event),0.,1.e-12)
    corrected=q.copy()
    corrected[idx]-=coeff
    require(np.max(abs(centered(np.diff(corrected))-residual))<1.e-11,'Pulse timing')
    close(float(q0@q0),float(residual@residual+event@event),1.e-12)
    den=np.linalg.norm(p0)*np.linalg.norm(q0)
    add=float(p0@event/den)
    rest=float(p0@residual/den)
    close(float(p0@q0/den),add+rest,1e-11)
    return corrected,dict(share=float(event@event/(q0@q0)),event_same=add,remainder_same=rest,
        residual_var=float(residual@residual/(len(p0)-1)),coefficients=coeff.tolist())


def calendar(p,q):
    tests={}
    table=[]
    for declared in [True,False]:
        off=pv.holidays(declared)
        for impact in (0.,.5,1.):
            exposure=DAYS-impact*off
            value=q-np.log(exposure)
            key=('planned' if declared else 'final')+'_'+str(impact)
            tests[key]=describe(p,value)
            for j,k in enumerate(pv.MAIN):
                table.append(dict(key=key,month=k,days=DAYS[j],holiday=off[j],
                               exposure=exposure[j],level=q[j],rate=value[j]))
    # Partition raw growth into duration and log rate, comparing extension to plan.
    full=lambda days:np.diff(np.log(days[:3]))
    basis=full(DAYS)
    plan=full(DAYS-pv.holidays(True))
    total=full(DAYS-pv.holidays(False))
    observed=np.diff(q[:3])
    pieces=dict(month_length=basis,plan_effect=plan-basis,extension=total-plan,
                final_calendar=total,residual=observed-total)
    require(np.max(abs(sum([pieces[k] for k in ('month_length','plan_effect','extension','residual')])
                           -observed))<1e-12,'Log add-up')
    return tests,{k:v.tolist() for k,v in pieces.items() if k!='residual'},table


def pulses(p,q):
    details=[]
    triples=[]
    scores={}
    corrected=q.copy()
    for label,(i,j) in zip(('early','late'),DATES,strict=True):
        feb=[t-i for t in range(i,j) if pv.MAIN[t].endswith('-02')]
        x,stat=pulse(p[i:j],q[i:j],feb)
        for k,co in zip(feb,stat['coefficients'],strict=True):
            pos=i+k
            term=q[pos]-.5*(q[pos-1]+q[pos+1])
            close(co,term,1.e-12)
            triples.append(dict(month=pv.MAIN[pos],down=bool(q[pos]<q[pos-1]),
                      up=bool(q[pos+1]>q[pos]),coef=term))
        corrected[i:j]=x
        scores[label]={k:v for k,v in stat.items() if k!='coefficients'}
    for j in range(34):
        v,d=pulse(p[:34],q[:34],[j])
        d['coefficient']=d.pop('coefficients')[0]
        details.append(dict(j=j,month=pv.MAIN[j],ratio=float(np.var(np.diff(q[34:]),ddof=1)/
                                d['residual_var']),**d))
        if j==1:
            single=describe(p,np.r_[v,q[34:]])
            close(single['ratio'],details[-1]['ratio'])
    strongest=max(details,key=lambda a:a['ratio'])
    lev=centered(np.diff(q[:34]))
    anchor=triples[0]
    other=[x['coef'] for x in triples[1:]]
    first=dict(month=anchor['month'],troughs=sum(t['down'] and t['up']for t in triples),
         rank=int(1+sum(float(v)<anchor['coef'] for v in other)),n=len(triples),
         other_min=float(min(other)),other_max=float(max(other)),
         first_two_ss=float(lev[:2]@lev[:2]/(lev@lev)))
    return dict(february=details[1],strongest=strongest,triple=first,february_joint=scores,
                single=single,joint=describe(p,corrected)),details,triples


def run(base,book,raw,out):
    sig=fingerprints(FILES)
    baseline=w.validate(read(w.OUT))['market']['primary']
    target,data=m.empirical(base)
    p,q=data.T
    source=pv.original(book,base)
    require(np.allclose(q,np.log([source[k][-1] for k in pv.MAIN]),atol=1.e-14,rtol=0.),
            'Source to model calendar')
    heads,details=pv.public(raw)
    version,series,comparisons=pv.versions(source,heads)
    basis=describe(p,q)
    close(basis['ratio'],baseline['quantity_ratio'],1.e-10)
    for label,t in zip(('early','late'),target,strict=True):
        close(basis[label]['same'],t['shape'][2],1.e-11)
        close(basis[label]['var'],t['sd'][1]**2,1.e-11)
    # Same physical flow in 10^4 tonnes, not a log-growth change.
    scaled=describe(p,q-np.log(1.e4))
    consistency=max(abs(v-scaled[k][f]) for k in ('early','late')for f,v in basis[k].items())
    changes={}
    for n in (4,12):
        copy=q.copy()
        copy[:n]=np.log(series[:n,0])
        changes[str(n)]=dict(centers=describe(p,copy),box=rounding(q,series[:n]))
    cases,dates,traces=calendar(p,q)
    scores,tab,triples=pulses(p,q)
    result=dict(sha256_lf=sig,source=dict(workbook=pv.core.EXPECTED_HASHES['smm'],
                months=len(source),observed=69,series=6,raw=details,failed=pv.BLOCKED),
                summary=dict(baseline=basis,release=version,unit=float(consistency),
                  contributions=pv.contributions(source),sensitivity=changes,
                  calendars=cases,dates=dates,pulses=scores))
    validate(result)
    return finish(private_directory(out),result,{'release.csv':comparisons,'calendar.csv':traces,
             'pulse.csv':tab,'triples.csv':triples,'raw.csv':details})


def validate(r):
    check_hashes(r,FILES)
    z=r['summary']
    records=r['source']
    require(records['workbook']==pv.core.EXPECTED_HASHES['smm'] and records['months']==86
            and records['observed']==69 and records['series']==6 and len(records['raw'])==26
            and z['unit']<1.e-11,'Calendar and data checks')
    for got,known in zip(records['raw'],pv.SOURCES,strict=True):
        require(got['key']==known['key'] and got['original']==(got['sha256']==known['sha256']),
                'Public source hash')
    for key,d in z['release']['fields'].items():
        require(d['n']==(11 if 'ytd' in key else 12) and d['matches']+len(d['outside'])==d['n'],
                'Receipt count')
    for k in ['decline','rebound']:
        t=z['contributions'][k]
        close(sum(t[s]for s in ['brine','mica','spodumene','route_gap']),1.)
        close(sum(t[s]for s in ['industrial','battery','grade_gap']),1.)
    for n in [4,12]:
        v=z['sensitivity'][str(n)]
        box=v['box']
        require(box['n']==2**n and box['ratio_low']<=v['centers']['ratio']<=box['ratio_high']
                and box['corner_high']<=box['maximizing']+1.e-10 and box['width']<1.e-10,'Box range')
        if box['book_in_box']:
            require(box['ratio_low']<=z['baseline']['ratio']<=box['ratio_high'],'Source level')
    cal=z['calendars']
    require(len(cal)==6 and cal['planned_0.0']==cal['final_0.0'],'Schedules')
    prior=read(w.OUT)['summary']['market']
    close(z['baseline']['ratio'],prior['primary']['quantity_ratio'],1.e-10)
    reference=next(t for t in prior['table'] if t['part']=='all' and t['volume']=='daily_rate'
                   and t['price']=='real')
    for k in ('planned_0.0','final_0.0'):
        close(cal[k]['ratio'],reference['quantity_ratio'])
    for t in [z['baseline'],*cal.values(),*(v['centers'] for v in z['sensitivity'].values())]:
        close(t['ratio'],t['late']['var']/t['early']['var'],1.e-10)
        for key in ('early','late'):
            close(t[key]['price_var'],z['baseline'][key]['price_var'],1e-10)
            close(t[key]['same'],t[key]['cov']/np.sqrt(t[key]['var']*t[key]['price_var']),1.e-10)
    v=z['pulses']
    b=z['baseline']
    require(v['triple']['n']==6 and v['strongest']['ratio']>=v['single']['ratio']-1.e-10,'Pulses')
    for key in ('february','strongest'):
        a=v[key]
        close(a['ratio'],b['ratio']/(1-a['share']),1.e-10)
        close(b['early']['same'],a['event_same']+a['remainder_same'],1.e-10)
    for k in ['early','late']:
        t=v['february_joint'][k]
        close(t['residual_var'],b[k]['var']*(1-t['share']))
        close(t['residual_var'],v['joint'][k]['var'])
    close(v['joint']['ratio'],v['joint']['late']['var']/v['joint']['early']['var'])
    return z


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('base','book','raw','out'):
        cli.add_argument('--'+name,type=Path)
    args=cli.parse_args()
    vals=[args.base,args.book,args.raw,args.out]
    require(not any(vals) or all(vals),'Supply all four arguments to replay')
    record=run(*vals) if args.base else read(OUT)
    summary=validate(record)
    if args.base and OUT.exists():
        a=read(OUT)
        if summary!=a['summary']:
            print('Exact summary differs. Retain for numerical and source review.')
        print('Same pages by digest',sum(x['original']for x in record['source']['raw']))
    print('Rounding, February, original',summary['sensitivity']['4']['box'],
          summary['pulses']['february']['ratio'],summary['baseline']['ratio'])
