"""Independent original-equation check of 1 + 16 + 256 nodes per saved bridge."""
import argparse
from dataclasses import replace
from decimal import localcontext
from pathlib import Path
import time

import numpy as np

from model.dsge.residuals import evaluate
from model.dsge.shocks import kernel
from model.dsge.state import Branch,next_state
from . import depth_solve as d
from .euler_precision import dec,discount,E35
from .record import (check_hashes,digest,fingerprints,private_directory,read,require,write_json)

s=d.s
PLAN=d.PLAN
FILES=[*d.FILES,Path(__file__).resolve()]


def precision(c,branches,p,eq):
    with localcontext() as ctx:
        ctx.prec=60
        future=[dec(b.choice.consumption[1]) for b in branches]
        x=discount(dec(1/c.gross_rate),dec(p.beta),dec(c.consumption[1]),future,int(p.gamma[1]))
        return float(abs(x-dec(eq[E35[1]])))


def inspect(st,c,raw,m,err,branches=None):
    check=s.assess(st,c,raw,m.p,err)
    if 'domain' not in check:
        eq=raw['residuals']
        check.update(e35=eq[E35[1]],e22=eq['E22.futures_I'])
        if branches is not None:
            gap=precision(c,branches,m.p,eq)
            require(gap<2e-14,'E35 precision')
            check['decimal']=gap
    if not check['passed'] or branches is not None:
        check.update(state=st.as_dict(),choice=c.as_dict(),residuals=raw['residuals'])
    return check


def from_control(m,st,before,y):
    # Build contemporaneous accounting afresh. Do not feed positive inherited stock to B.
    x=m.pack_state(replace(st,inventory_prev=0.))[None]
    a=s.physical(m,x,before,y)
    return s.frozen.unpack(m,a,0)


def check(m,record):
    require('controls' in record,'No finite bridge')
    u=np.array(record['controls'])
    initial=np.array(record['start'])
    x,_=s.initial(m,record['draw'])
    before=m.c0.q*record['ratio']
    state=replace(m.unpack_state(x[0]),inventory_prev=before)
    choice=from_control(m,state,before,u[0])
    base=from_control(m,state,before,initial[0])
    # Scaled residuals only verify the stored solver record; raw checks are separate.
    scaled=d.peak(d.Bridge(m,x,before)(u))
    require(abs(scaled-record['history'][-1]['size'])<PLAN['comparison'] and
            record['target']==(scaled<=d.GOAL),'Stored solve result')
    law=kernel(m.p)
    children=[]
    first={}
    second={}
    states={}
    for i,(prob,e) in enumerate(law):
        st=next_state(state,choice,e,m.p)
        require(st.inventory_prev==0,'Terminal rule requires zero inherited stock')
        future_c=from_control(m,st,0.,u[1+i])
        frozen_c,frozen_raw,_=s.frozen.at_point(m,st)
        children.append(Branch(prob,e,st,future_c))
        below=[]
        for j,(pr,eps) in enumerate(law):
            ns=next_state(st,future_c,eps,m.p)
            fc,raw,err=s.frozen.at_point(m,ns)
            key=f'{i}_{j}'
            states[key]=ns
            second[key]=inspect(ns,fc,raw,m,err)
            below.append(Branch(pr,eps,ns,fc))
        direct=evaluate(st,future_c,below,m.p,s.TOL)
        row=inspect(st,future_c,direct,m,0.,below)
        row['same_state_B']=dict(e35=frozen_raw['residuals'][E35[1]],
            peak=frozen_raw['max_abs_residual'],cI=frozen_c.consumption[1],
            rate=frozen_c.gross_rate,P=frozen_c.spot,Q=frozen_c.q)
        first[str(i)]=row
    root=evaluate(state,choice,children,m.p,s.TOL)
    head=inspect(state,choice,root,m,0.,children)
    # Evaluate B throughout one selected complete 16-way successor set without its duplicate shortcut.
    target=max(second,key=lambda k:second[k]['peak'])
    probe,_=s.au.wealth_cross.scalar(m,states[target])
    require(abs(probe['max_raw']-second[target]['peak'])<PLAN['comparison'] and
            probe['passed']==second[target]['passed'],'Scalar second date')
    return dict(draw=record['draw'],ratio=record['ratio'],scaled=scaled,baseline=base.as_dict(),
                target=record['target'],current=head,first=first,second=second,
                passed=record['target'] and all(z['passed'] for z in [head,*first.values(),*second.values()]),
                scalar=dict(path=target,**probe))


def run(base,root,source,solves,out):
    m,meta=d.header(base,root,source)
    sig=fingerprints(FILES)
    index=read(solves/'index.json')
    check_hashes(index,d.FILES)
    require(index['policy']==meta['policy'] and
            set(index['files'])=={d.name(*v) for v in d.grid(index['stage'])},'Complete grid')
    folder=private_directory(out)
    t=time.monotonic()
    files={}
    for key,h in index['files'].items():
        require(digest(solves/key)==h,'Changed controls')
        record=read(solves/key)
        check_hashes(record,d.FILES)
        try:
            result=check(m,record)
        except (FloatingPointError,ValueError,OverflowError,ZeroDivisionError) as ex:
            result=dict(draw=record['draw'],ratio=record['ratio'],passed=False,error=str(ex))
        d.dump(folder/key,result)
        files[key]=digest(folder/key)
        print(key,round(time.monotonic()-t,1),result['passed'],result.get('error'),
              result.get('current',{}).get('E24'),
              [sum(not v['passed'] for v in result.get(g,{}).values()) for g in ('first','second')],
              flush=True)
    require(sig==fingerprints(FILES),'Source drift')
    write_json(folder/'index.json',dict(stage=index['stage'],sha256_lf=sig,
              files=files,solves=digest(solves/'index.json'),policy=meta['policy']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('base','root','source','solves','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    args=cli.parse_args()
    run(args.base,args.root,args.source,args.solves,args.out)
