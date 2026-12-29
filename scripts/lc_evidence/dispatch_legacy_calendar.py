"""#743. Separate the target-day exposure from opening inventory composition."""
import argparse
from calendar import monthrange
from datetime import date,timedelta
from pathlib import Path

import numpy as np

from . import dispatch_legacy_goods as prior
from .record import ROOT,read,write_json,require

REG=ROOT/'references/lc_evidence_dispatch_legacy_calendar_20261229.json'
PUBLIC=ROOT/'docs/validation/lc_evidence_dispatch_legacy_calendar_20261229.json'
FILES=[*prior.FILES,prior.PUBLIC,REG,Path(__file__).resolve()]
A,B,EPS=prior.A,prior.B,prior.EPS
CASES=('monthly','flex_days','gate_days')
TARGET='2026-03'


def signature():
    return prior.old.prior.src.linked.choice.signature(FILES)


def calendar(d,e):
    first,second=(date.fromisoformat(m+'-01') for m in (d,e))
    require((second-timedelta(days=1)).replace(day=1)==first,'Two consecutive calendar months')
    return np.array([monthrange(v.year,v.month)[1] for v in (first,second)])/(first-timedelta(days=1)).day


def lower(x,box,observed):
    """Minimum required gate relative to the most favorable inherited shipment.

    Let r be the opening protected quantity. The model-opening correction is
    (2-a)*(reported s0 minus S0) with 2-a = 1 + physical loss. If S0 is also
    the reported s0, the two effects on losses and free inventory cancel.
    """
    _,lo,hi=box
    loss=1.-A
    minimum=(1.-B*(1.+loss))*lo[1]+(1.-B)*lo[4]-loss*hi[3]-hi[5]
    require(minimum>0.,'Positive net two-period requirement')
    gross=x['prev_physical'][:,0]
    protected=gross-x['prev_free'][:,0]
    required=minimum/hi[0]+A*protected
    if not observed:
        required+=(1.+loss)*(lo[2]/hi[0]-gross)
    gate=(x['picked']+x['flex']).sum(1)
    require(np.all(gate>0.),'Positive reference gate')
    return required-gate,required/gate-1.


def condition(x,early,observed):
    lhs,coef=prior.constraints(x,early,False)
    if not observed:
        return lhs,coef
    # Reconstruct the six observation columns with X0 replaced by measured s0.
    # For each unit change in X0, the model free opening changes by one,
    # and physical stock in months 1 and 2 changes by a and a^2.
    unit=np.zeros_like(x['q'])
    unit[:,0]=1.
    bumped={**x,'prev_physical':x['prev_physical']+unit,'prev_free':x['prev_free']+unit}
    other,nextcoef=prior.constraints(bumped,early,False)
    np.testing.assert_array_equal(other,lhs)
    slope=nextcoef[:,:,0]-coef[:,:,0]
    coef[:,:,0]-=slope*x['prev_physical'][:,:1]
    coef[:,:,2]+=slope
    return lhs,coef


def check_case(x,box,observed):
    no,rate=lower(x,box,observed)
    central,policy=lower(x,(box[0],)*3,observed)
    pairs=[]
    for advance in (False,True):
        lhs,coef=condition(x,advance,observed)
        center=prior.interval(*prior.eliminate(lhs,coef@box[0]))[0]
        printed=prior.rounded(lhs,coef,box,center)
        require(not np.any(center & (central>EPS)) and not np.any(printed & (no>EPS)),
                'Every witness must pass the independent gate lower bound')
        pairs.append((center,printed))
    ok,wide=[np.logical_or.reduce(z) for z in zip(*pairs,strict=True)]
    return dict(center=float(ok.mean()),printed=float(wide.mean()),excluded=float((no>EPS).mean()),
                min_gap=float(no.min()),min_fraction=float(rate.min()))


def window(x,box,days):
    out={}
    for kind,flex in [('monthly',x['flex']),('flex_days',x['flex']*days),
                       ('gate_days',x['gate']*days-x['picked'])]:
        require(flex.min()>=0.,'A fixed protected contract must be funded first')
        aug={**x,'flex':flex}
        for observed,label in enumerate(('model','survey')):
            out[kind+'_'+label]=check_case(aug,box,bool(observed))
    return out


def pool(items):
    return {name:{field:float(np.mean([v[name][field] for v in items]))
                  for field in ('center','printed','excluded')} for name in items[0]}


def project(inputs):
    ref=prior.old.prior
    ref.verify(read(inputs/'summary.json'))
    data=list(ref.src.load(inputs))
    details={}
    for i in ref.src.linked.seq.pairs():
        day,r,arms=data[i]
        panel=ref.prepare(arms['D'],arms['D']['prev_q'][:,:1])
        nxt,second,_=data[i+1]
        details[day]=window(panel,ref.bounds.box(r,second),calendar(day,nxt))
        print('Calendar',len(details),flush=True)
    body=dict(id=743,source=signature(),all=pool(list(details.values())),
              counter=pool([details[d] for d in prior.COUNTER]),march=details[TARGET])
    verify(body)
    return body,details


def verify(body):
    spec=read(REG)
    source=read(prior.PUBLIC)
    prior.verify(source)
    require(set(body)=={'id','source','all','counter','march'} and
            body['source']==signature() and body['id']==spec['id']==743 and
            spec['source']==742 and spec['band']==B and spec['survival']==A,'Unchanged physical test')
    for name in ('all','counter','march'):
        panel=body[name]
        require(set(panel)=={k+'_'+a for k in CASES for a in ('model','survey')},'All six stress cases')
        for x in panel.values():
            fields={'center','printed','excluded'}
            if name=='march':
                fields|={'min_gap','min_fraction'}
                require((x['min_gap']>EPS)==(x['excluded']==1.) and
                        (x['min_fraction']>0.)==(x['min_gap']>0.),'Minimum required gate difference')
            require(set(x)==fields and all(type(v) in (float,int) and np.isfinite(v) for v in x.values())
                    and 0.<=x['center']<=x['printed']<=1. and
                    0.<=x['excluded']<=1.-x['printed']+EPS,'Support and necessary bound')
        if name!='march':
            old=source[name]['rates']['either_carry']
            require(abs(panel['monthly_model']['center']-old['envelope'])<EPS
                    and abs(panel['monthly_model']['printed']-old['printed'])<EPS,'Exactly #742')
    return prior.old.prior.src.linked.choice.hash_object(body)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--inputs',type=Path)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    a=cli.parse_args()
    require(bool(a.inputs)==bool(a.out) and (not a.publish or a.inputs),'Both private paths')
    if a.inputs:
        require(not a.out.resolve().is_relative_to(ROOT),'Keep data private')
        result,details=project(a.inputs)
        for key,value in [('summary',result),('details',details)]:
            path=a.out/(key+'.json')
            if not path.exists():
                write_json(path,value)
            require(read(path)==value,'Repeatable sensitivity')
        if a.publish and not PUBLIC.exists():
            write_json(PUBLIC,result)
        if PUBLIC.exists():
            require(read(PUBLIC)==result,'Identical aggregate')
        print(verify(result))
    else:
        print(verify(read(PUBLIC)))
