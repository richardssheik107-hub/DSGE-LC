"""#709. Can activating unused capacity or retaining the original mix match the lines?"""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from . import (dispatch_native_release as old, dispatch_headroom_rate as rates,
               dispatch_headroom_mix as fixed)
from .record import ROOT, require, read, fingerprints, write_json

REG=ROOT/'references/lc_evidence_dispatch_headroom_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_headroom_20261228.json'
FILES=list(dict.fromkeys([*old.FILES,old.PUBLIC,*rates.FILES,*fixed.FILES,REG,Path(__file__).resolve()]))
RULES=('base','mix','free_mix','active','active_mix','active_free_mix')
DATES=('2025-08','2025-09','2026-04','2026-05','2026-06')
TOL=1.e-10


def signature():
    return old.actual.scale.reserve.carry.advance.hash_object(fingerprints(FILES))


def check_lp(lo,hi,t,u,r,c,w,B,mix,spare,activation,goal):
    # Minimize either the common activation fraction or the transfer total.
    I=np.eye(3)
    growth=spare if activation else mix
    A=[*np.column_stack((I,-growth)),*np.column_stack((I,np.zeros(3) if activation else -mix)),
       *np.column_stack((-I,np.zeros(3) if activation else mix)),[-1.,-1.,-1.,0.]]
    b=[*(t+u),*(t+r),*(-t),-B]
    if not activation:
        A.extend(np.column_stack((np.zeros((3,3)),mix)))
        b.extend(w)
    result=linprog([0.,0.,0.,1.],A_ub=A,b_ub=b,bounds=[*zip(lo,hi,strict=True),(0.,1. if activation else c)],
                   method='highs-ds',options={'primal_feasibility_tolerance':TOL,'dual_feasibility_tolerance':TOL})
    require((result.status==2 and goal is None) or
            (result.success and goal is not None and np.max(np.array(A)@result.x-b)<=TOL and
             np.max(lo-result.x[:3])<=TOL and np.max(result.x[:3]-hi)<=TOL),
            'Independent fixed-share or installed-capacity LP')
    if goal is None:
        return 0.
    gap=abs(goal-result.fun)
    require(gap<=TOL,'Minimum physical assignment reproduced')
    return gap


def compare(args,mix,spare,extra,check):
    lo,hi,t,u,r,c,w,B=args
    lower=np.maximum(lo,t)
    upper=np.minimum(hi,t+r)
    rate=rates.rate(lower,upper,t+u,spare,B)
    base=rate==0.
    active=rate is not None
    locked=fixed.project(*args,mix)
    unlocked=old.analytic.project(*args)
    cap=np.minimum(w+extra[0],extra[1])
    raised=(lo,hi,t,u+spare,r,c,cap,B)
    locked_full=fixed.project(*raised,mix)
    unlocked_full=old.analytic.project(*raised)
    flags=(base,locked is not None,unlocked is not None,active,
           locked_full is not None,unlocked_full is not None)
    require(flags[0]<=flags[1]<=flags[2]<=flags[5] and flags[0]<=flags[3]<=flags[4]<=flags[5]
            and flags[1]<=flags[4],'Permitting activation or changing mix cannot reduce support')
    if active:
        q=np.minimum(upper,t+u+rate*spare)
        require(0.<=rate<=1. and np.all(q>=lower-TOL) and q.sum()>=B-TOL,'Minimum activation witness')
    gap=0.
    if check:
        gap=max(check_lp(*args,mix,spare,is_act,z) for is_act,z in ((True,rate),(False,locked)))
    return np.array([*flags,rate or 0.],float),gap


def batch(t,x,v,j,g,width):
    raw=old.cells.extract(t,x,v,j)
    z=t.allocation(x[j],v[j])
    m=t.m
    K=x[j][:,6]+x[j][:,9:11]@m.p.ramp_weights
    a=np.column_stack([z['a_'+k] for k in old.ROUTES])
    slack=K[:,None]-a
    require(np.all(slack>0.) and np.all(a>0.),'Positive unused installed capacity by route')
    spare=m.usable*slack*m.other
    extra=m.usable*slack*m.ded*m.mix
    np.testing.assert_allclose(raw['own']+raw['room']+spare,K[:,None]*m.usable*m.other,rtol=0.,atol=1.e-8)
    np.testing.assert_allclose(raw['toll']+raw['toll_room']+extra,K[:,None]*m.usable*m.ded*m.mix,
                               rtol=0.,atol=1.e-8)
    results=[]
    worst=0.
    for k in range(8**j):
        y={key:item[k] for key,item in raw.items()}
        paths,_=old.programs(y,g,width)
        *params,B=paths[old.RULES.index('dedicated')]
        rows=[]
        for floor in (B,paths[old.RULES.index('tail')][-1]):
            stats,e=compare((*params,floor),m.mix,spare[k],(extra[k],y['own']),k in (0,8**j-1))
            worst=max(worst,e)
            rows.append(stats)
        results.append(rows)
    return np.array(results),worst


def group(items):
    result={}
    for i,case in enumerate(('batch','tail')):
        columns=[x[:,i] for x in items]
        means=np.array([x.mean(0) for x in columns]).mean(0)
        count=np.array([x.max(0) for x in columns])
        result[case]=dict(tests={k:dict(any=int(count[:,j].sum()),mass=float(means[j]))
                                 for j,k in enumerate(RULES)},
                          conditional_extra=float(means[-1]/(means[3]-means[0]))
                          if means[3]>means[0] else None)
    return result


def project(base,root):
    stamp=signature()
    old.verify(read(old.PUBLIC))
    growth=old.actual.observed(base)
    src=old.paired.prior.prior
    seq=src.generate(base,root,'i1_near','B',0,1)
    totals={k:[] for k in old.CASES}
    n=0
    worst=0.
    for i,day in enumerate(old.actual.DAYS):
        parts={k:[] for k in totals}
        for k in range(8):
            d,index,j,t,(x,v),seal=next(seq)
            require((d,index)==(day,k) and seal['arm']=='both','Original committed plant')
            n+=8**j
            with src.market.model.installed(t,'both'):
                for name,width in old.CASES.items():
                    data,gap=batch(t,x,v,j,growth[i],width)
                    parts[name].append(data)
                    worst=max(worst,gap)
        for name in totals:
            totals[name].append(np.concatenate(parts[name]))
        print('installed bounds',i+1,n,flush=True)
    require(next(seq,None) is None,'No additional date or opening')
    output={name:dict(all=group(arrays),events={day:group([arrays[old.actual.DAYS.index(day)]])
                                                for day in DATES}) for name,arrays in totals.items()}
    result=dict(id=709,source=stamp,targets=n,error=worst,linear=176*2*2*2*2,cases=output)
    verify(result)
    return result


def verify(body):
    ref=read(old.PUBLIC)
    old.verify(ref)
    require(body['id']==read(REG)['id']==709 and body['source']==signature() and
            body['targets']==1856 and body['linear']==2816 and 0<=body['error']<=TOL and
            set(body['cases'])==set(old.CASES),'Original targets, capacities and checks')
    for key,panels in body['cases'].items():
        require(set(panels['events'])==set(DATES),'Registered months')
        for name,data in {'all':panels['all'],**panels['events']}.items():
            n=22 if name=='all' else 1
            require(set(data)=={'batch','tail'},'Original and extended delivery')
            for label,r in data.items():
                tests=r['tests']
                require(set(tests)==set(RULES) and ((r['conditional_extra'] is None and
                        tests['active']['mass']==tests['base']['mass']) or
                        (r['conditional_extra'] is not None and 0.<r['conditional_extra']<=1.+TOL)),
                        'Signed activated subset')
                for rule,j in tests.items():
                    require(0<=j['mass']<=j['any']/n+TOL<=1.+TOL,'Month and mass')
                for field in ('any','mass'):
                    a,b,c,d,e,f=[tests[rule][field] for rule in RULES]
                    require(a<=b<=c<=f and a<=d<=e<=f and b<=e and
                            all(tests[s][field]<=data['batch']['tests'][s][field] for s in RULES),
                            'Activation and assignment order')
                    if name=='all':
                        reference=ref['cases'][key]['all']['tests']
                        require(a==reference['protected' if label=='batch' else 'tail'][field] and
                                (label=='tail' or c==reference['dedicated'][field]),'Reproduce #707')
    return old.actual.scale.reserve.carry.advance.hash_object(body)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path)
    p.add_argument('--private',type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    require(bool(args.base)==bool(args.private),'Both private sources')
    data=project(args.base,args.private) if args.private else None
    if args.publish:
        require(data is not None,'Private review before publication')
        if not PUBLIC.exists():
            write_json(PUBLIC,data)
    result=read(PUBLIC)
    if data is not None:
        require(result==data,'Same joint replay')
    print('Reconciled private inputs' if data else 'Portable checks',verify(result))
