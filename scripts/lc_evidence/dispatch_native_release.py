"""#707. Joint route growth, fixed plant slots, feed and inherited delivery tests."""
import argparse
from pathlib import Path
import numpy as np
from . import live_tree as _factory
from . import (dispatch_native_cells as cells, dispatch_native_observed as actual,
               dispatch_native_projection as analytic, dispatch_native_lp as lp,
               dispatch_overlap_release as paired)
from .record import ROOT, require, read, write_json, fingerprints

REG=ROOT/'references/lc_evidence_dispatch_native_20261228.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_native_20261228.json'
FILES=list(dict.fromkeys([*paired.FILES,paired.PUBLIC,*cells.FILES,*actual.FILES,
                         actual.scale.PUBLIC,*analytic.FILES,*lp.FILES,REG,Path(__file__).resolve()]))
RULES=('batch','ore','slots','short','protected','gate','tail','dedicated','pooled','new','tail_new')
ROUTES=('sc','mica','salt')
CASES={'center':0.,'band':.01}
TOL=1.e-10


def signature():
    return actual.scale.reserve.carry.advance.hash_object(fingerprints(FILES))


def programs(y,g,width):
    t=y['toll']
    q=y['q']
    current=q.sum()
    lo=y['prev']*np.exp(g-width)
    hi=y['prev']*np.exp(g+width)
    # hi already bounds total line output, so it is also a loose own-output bound.
    slots=y['own']+y['room']
    spare=y['toll_room']
    start=np.r_[y['own'][:2]+y['ore'],hi[2]]
    final=np.r_[y['own'][:2]+y['floor'],hi[2]]
    zero=np.zeros(3)
    fresh=y['fresh_limit']
    pool=y['batch']-t.sum()
    B=y['batch']
    now=max(B,current-y['free'])
    tail=max(B,current-y['free_floor'])
    require((slots>0.).all() and 0.<fresh<=pool+TOL and B<=now<=tail+TOL
            and np.all(start+TOL>=final),'Shared delivery and conversion limits')
    paths=[]
    def record(u,r,minimum=B,c=0.,w=zero,merged=False):
        # A transferred own slot cannot be counted again as dedicated capacity.
        top=np.minimum(hi,t+slots+spare) if merged else hi
        paths.append((lo,top,t,u,r,float(c),w,float(minimum)))
    record(hi,hi)
    record(hi,final)
    record(slots,hi)
    record(slots,start)
    record(slots,final)
    record(slots,final,now)
    record(slots,final,tail)
    record(slots,final,B,fresh,np.minimum(spare,y['own']))
    record(slots,final,B,fresh,y['own'],True)
    record(slots,final,B,pool,y['own'],True)
    record(slots,final,tail,pool,y['own'],True)
    require(len(paths)==len(RULES),'All production screens')
    diagnostics=np.r_[lo>t+slots+TOL,lo>t+slots+spare+TOL,
                      lo[:2]>t[:2]+final[:2]+TOL,hi.sum()+TOL<tail]
    return paths,diagnostics


def compare(args,check):
    lo,hi,t,u,r,c,w,B=args
    goal=analytic.project(*args)
    # An empty route interval is already a direct certificate of infeasibility.
    empty=np.any(hi<lo)
    gap=0.
    if check:
        answer=lp.solve(*args) if not empty else None
        require((answer is None)==(goal is None),'Independent route feasibility')
        if goal is not None:
            gap=abs(answer-float(goal[1].sum()))
            require(gap<=TOL,'Minimum total transfer, two methods')
    if goal is None:
        return (0.,0.),gap,int(check and not empty)
    q,x=goal
    require(not empty and max(np.max(np.stack((lo-q,q-hi,t+x-q,q-t-x-u,q-t-x-r,-x,x-w))),
            x.sum()-c,B-q.sum())<=TOL,'Original joint tonnage witness')
    return (1.,float(x.sum())),gap,int(check)


def screen(y,g,width,check):
    options,diag=programs(y,g,width)
    data=[]
    error=0.
    n=0
    for args in options:
        (ok,amount),gap,used=compare(args,check)
        data.append((ok,amount/y['prev'].sum()))
        error=max(error,gap)
        n+=used
    return np.array(data),diag,error,n


def group(blocks,mask):
    rows=[b for b,use in zip(blocks,mask,strict=True) if use]
    meters=np.array([x.mean(0) for x,d in rows])
    flags=np.array([x[:,:,0].max(0) for x,d in rows])
    causes=np.array([d.mean(0) for x,d in rows]).mean(0)
    result={}
    for k,rule in enumerate(RULES):
        mass,unconditional=meters[:,k].mean(0)
        result[rule]=dict(any=int(flags[:,k].sum()),mass=float(mass),
                          transfer=float(unconditional/mass) if mass else None)
    return dict(n=len(rows),tests=result,own_excess=causes[:3].tolist(),
                total_excess=causes[3:6].tolist(),feed_excess=causes[6:8].tolist(),
                low_for_gate=float(causes[-1]))


def project(base,root):
    stamp=signature()
    paired.verify(read(paired.PUBLIC))
    actual.scale.verify(read(actual.scale.PUBLIC))
    growth=actual.observed(base)
    require(tuple(actual.ROUTES)==ROUTES and tuple(actual.DAYS)==tuple(paired.prior.signed.titles.DAYS),
            'Native order and original list')
    src=paired.prior.prior
    seq=src.generate(base,root,'i1_near','B',0,1)
    tables={name:[] for name in CASES}
    worst=0.
    minimum=np.inf
    negative=0
    checks=targets=0
    for i,day in enumerate(actual.DAYS):
        points={name:[] for name in CASES}
        for k in range(8):
            d,index,j,t,(x,v),seal=next(seq)
            require((d,index)==(day,k) and seal['arm']=='both','Same signed D history')
            with src.market.model.installed(t,'both'):
                raw=cells.extract(t,x,v,j)
            size=8**j
            minimum=min(minimum,float(raw['free_floor'].min()))
            negative+=int((raw['free_floor']<0.).sum())
            targets+=size
            for a in range(size):
                y={key:z[a] for key,z in raw.items()}
                for key,width in CASES.items():
                    table,diag,error,n=screen(y,growth[i],width,a in (0,size-1))
                    points[key].append((table,diag))
                    worst=max(worst,error)
                    checks+=n
        for key,values in points.items():
            tables[key].append(tuple(map(np.stack,zip(*values,strict=True))))
        print('audited',i+1,targets,checks,flush=True)
    require(next(seq,None) is None,'No unprocessed date or initial state')
    q1=np.array([int(d[5:])<=3 for d in actual.DAYS])
    masks=dict(all=np.ones(22,bool),q1=q1,rest=~q1)
    result=dict(id=707,source=stamp,targets=targets,linear=checks,error=worst,
                minimum_discounted_free=minimum,negative_floors=negative,
                empty=2*176*len(RULES)*len(CASES)-checks,
                cases={name:{g:group(b,m) for g,m in masks.items()} for name,b in tables.items()})
    verify(result)
    return result


def verify(body):
    paired.verify(read(paired.PUBLIC))
    actual.scale.verify(read(actual.scale.PUBLIC))
    reg=read(REG)
    require(body['id']==reg['id']==707 and body['source']==signature() and
            body['minimum_discounted_free']>=-TOL/.99**3 and
            0<=body['negative_floors']<=1856 and
            (body['negative_floors']>0)==(body['minimum_discounted_free']<0.) and
            reg['half']==list(CASES.values()) and reg['tol']==TOL and body['targets']==1856 and
            body['linear']>0 and body['empty']>=0 and body['linear']+body['empty']==2*176*len(RULES)*2
            and 0.<=body['error']<=TOL and set(body['cases'])==set(CASES),'All registered addresses')
    for name,panels in body['cases'].items():
        require(set(panels)=={'all','q1','rest'},'Original quarter partition')
        for g,n in dict(all=22,q1=6,rest=16).items():
            z=panels[g]
            t=z['tests']
            require(z['n']==n and set(t)==set(RULES) and
                    len(z['feed_excess'])==2 and len(z['own_excess'])==len(z['total_excess'])==3
                    and all(0<=a<=1. for a in (*z['own_excess'],*z['total_excess'],
                                              *z['feed_excess'],z['low_for_gate'])),'Known counts')
            for key,v in t.items():
                a=panels['q1']['tests'][key]
                b=panels['rest']['tests'][key]
                e=panels['all']['tests'][key]
                require(0.<=v['mass']<=v['any']/n+TOL<=1.+TOL and
                        ((v['transfer'] is None and v['mass']==0.) or
                         (v['mass']>0. and 0.<=v['transfer']<np.inf)) and
                        a['any']+b['any']==e['any'] and abs(6*a['mass']+16*b['mass']-22*e['mass'])<=TOL,
                        'Original weight and transfer conditioning')
            for field in ('any','mass'):
                for chain in ('tail gate protected short slots batch','protected ore batch',
                              'protected dedicated pooled new batch','tail tail_new new'):
                    values=[t[k][field] for k in chain.split()]
                    require(min(np.diff(values))>=-TOL,'Nested physical screens')
                for key,v in t.items():
                    require(v[field]<=body['cases']['band'][g]['tests'][key][field]+TOL,
                            'Wider growth band must preserve support')
    return actual.scale.reserve.carry.advance.hash_object(body)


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
