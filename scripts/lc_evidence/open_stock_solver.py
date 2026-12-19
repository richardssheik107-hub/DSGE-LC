"""An initial LC endowment for I, current liquidation, then unchanged B continuation."""
from dataclasses import replace
from pathlib import Path
import argparse
import json
import time

import numpy as np
from scipy.optimize import root

from model.dsge.residuals import evaluate
from model.dsge.state import Branch, next_state
from model.dsge.shocks import kernel
from . import region_audit as au
from .disk import frozen, margins
from .record import (HERE, ROOT, digest, fingerprints, private_directory, read,
                     require, write_json)

rp=au.rp
SCOPE=HERE/'open_stock_scope.json'
DESIGN=read(SCOPE)
TOL=rp.PLAN['raw']
SETTLE=rp.PLAN['settlement']
TARGET=DESIGN['reduced_target']
FILES=[*au.FILES,au.OUT,SCOPE,Path(__file__).resolve(),ROOT/'docs/06_equation_chain.md',
       *(ROOT/'model/dsge'/f'{k}.py' for k in ('economy','residuals','local_projection','state','shocks'))]


def initial(m,num):
    x=m.base.copy()
    if num is not None:
        x[:4]=np.array(m.p.shock_scales)*m.eps[num]
    a,h,_=m.adjusted(x[None])
    return x[None],np.r_[a[0]/m.positive_anchor,h[0,:2]/m.c0.q]


def physical(m,x,before,y):
    """Q remains production. E04 uses all available sales. E33 for W and I uses labor Q/a_L."""
    p=m.p
    pos=(m.positive_anchor*y[:-2])[None,:]
    h2=y[-2:]*m.c0.q
    h=np.r_[h2,-h2.sum()][None,:]
    if not (np.isfinite(y).all() and pos.min()>0):
        raise ValueError('Nonpositive current trial')
    production=pos[0,0]
    supply=production+p.inventory_survival*before
    if supply<=x[0,5]:
        raise ValueError('No flexible use')
    pos[0,0]=supply
    # All downstream and assembly identities use available quantity as in E25.
    a=m.recover(x,pos,h)
    w,P,q=(a[k][0] for k in ('w','spot','bond_price'))
    nw=a['nd'][0]+a['n0'][0]+production/p.al
    cq=(a['m'][0]*production+p.alpha_q/(p.nu_q+1)*production**(p.nu_q+1)/a['capacity'][0]**p.nu_q
        +p.adjustment_q/2*(production-x[0,4])**2)
    a['q'][0]=production
    a['nw'][0]=nw
    a['cq'][0]=cq
    # Recompute both changed budgets and clearing using the unadjusted financial owner's budget.
    b=x[0,m.bslice]
    old=x[0,m.hslice]
    pay=P-x[0,m.findex]
    cons=a['consumption'][0]
    nxt=a['next_bonds'][0]
    nxt[0]=(b[0]+w*nw-cons[0])/q
    nxt[1]=(b[1]+P*supply-w*production/p.al-cq-a['cj'][0]+old[0]*pay-cons[1])/q
    financial=(-sum(b)-sum(old)*pay-cons[3])/q
    a['raw_bond_sum'][0]=sum(nxt[:3])+financial
    nxt[3]=-sum(nxt[:3])
    return a


def system(m,x,before,y):
    a=physical(m,x,before,y)
    nxt=m.successors(x,a)[0]
    f=m.controls(None,nxt)
    if np.min(f['consumption'])<=0 or np.min(f['spot'])<=0:
        raise ValueError('Nonpositive successor trial')
    residual=m.conditions(x,a,{k:v[None] for k,v in f.items()},True)
    if not np.isfinite(residual).all():
        raise ValueError('Undefined residual')
    return residual


def solve(m,x,before,start):
    seen=0
    best=[np.inf,None]
    def objective(y):
        nonlocal seen
        seen+=1
        with np.errstate(invalid='raise',over='raise',divide='raise'):
            value=system(m,x,before,y)
            peak=float(np.max(abs(value)))
            if peak<best[0]:
                best[:]=peak,y.copy()
            return value
    try:
        fit=root(objective,start,method='hybr',options={k:DESIGN[k] for k in ('xtol','eps','maxfev','factor')})
        msg,ok=fit.message,bool(fit.success)
    except (FloatingPointError,ValueError,OverflowError,ZeroDivisionError) as exc:
        msg,ok=str(exc),False
    return dict(nfev=seen,success=ok,message=msg,peak=best[0] if best[1] is not None else None,
                vector=best[1].tolist() if best[1] is not None else None)


def assess(s,c,raw,p,err):
    failed=raw['domain_errors']
    eq=raw['residuals']
    if failed:
        return dict(passed=False,reason='domain',domain=failed,settlement=err)
    require(len(eq)==rp.PLAN['record_count'] and raw['branch_count']==16,'Conditional coverage')
    margin=margins(s,c,raw,p)
    other={k:v for k,v in eq.items() if not k.startswith('E24.')}
    worst=max(other,key=lambda k:abs(other[k]))
    loss=abs(other[worst])
    reasons=[]
    if loss>TOL:
        reasons.append(worst)
    if err>SETTLE:
        reasons.append('settlement')
    reasons.extend(k for k,v in margin.items() if v<=0)
    ok=bool(raw['passed'] and min(margin.values())>0 and err<=SETTLE)
    require(ok==(not reasons),'Failure scope')
    return dict(passed=ok,reason=','.join(reasons),settlement=err,peak=raw['max_abs_residual'],
                nonstock=loss,worst_other=worst,margin=margin,E09=eq['E09.production_foc'],
                E25=eq['E25.LC_market'],E24=raw['diagnostics']['inventory_gap'])


def audit(m,x,before,y):
    s=replace(m.unpack_state(x[0]),inventory_prev=before)
    a=physical(m,x,before,y)
    c=frozen.unpack(m,a,0)
    children=[]
    details=[]
    direct=m.successors(x,a)[0]
    for idx,(prob,e) in enumerate(kernel(m.p)):
        ns=next_state(s,c,e,m.p)
        require(ns.inventory_prev==0 and np.max(abs(m.pack_state(ns)-direct[idx]))<DESIGN['agreement'],
                'Next state mismatch')
        try:
            f,r,err=frozen.at_point(m,ns)
        except (ValueError,FloatingPointError,OverflowError,ZeroDivisionError) as exc:
            details.append(dict(passed=False,reason='undefined',message=str(exc)))
            f=m.choice(None,ns)
        else:
            check=assess(ns,f,r,m.p,err)
            if not check['passed']:
                check.update(residuals=r['residuals'],state=ns.as_dict(),choice=f.as_dict())
            details.append(check)
        children.append(Branch(prob,e,ns,f))
    raw=evaluate(s,c,children,m.p,TOL)
    current=assess(s,c,raw,m.p,0.)
    return dict(current=current,successors=details,state=s.as_dict(),choice=c.as_dict(),
                residuals=raw['residuals'])


def cases(m,num,ratios):
    x,y0=initial(m,num)
    good=[]
    for ratio in ratios:
        before=m.c0.q*ratio
        last=good[-1][1] if good else y0
        predictor=last
        if len(good)>=2:
            (a,u),(b,v)=good[-2:]
            predictor=v+(ratio-b)/(b-a)*(v-u)
        attempts=[solve(m,x,before,predictor)]
        if (attempts[0]['peak'] is None or attempts[0]['peak']>TARGET) and not np.array_equal(last,predictor):
            attempts.append(solve(m,x,before,last))
        best=min(range(len(attempts)),key=lambda j:attempts[j]['peak'] if attempts[j]['peak'] is not None else np.inf)
        r=attempts[best]
        info=dict(ratio=ratio,opening=before,available=before*m.p.inventory_survival,draw=num,
                  attempts=attempts,best=best,passed=False)
        if r['vector'] is not None:
            y=np.array(r['vector'])
            if r['peak']<=TARGET:
                good.append((ratio,y))
            try:
                with np.errstate(invalid='raise',over='raise',divide='raise'):
                    evidence=audit(m,x,before,y)
            except (ValueError,FloatingPointError,OverflowError,ZeroDivisionError) as exc:
                info['error']=str(exc)
            else:
                info.update(evidence)
                info['passed']=bool(r['peak']<=TARGET and evidence['current']['passed'] and
                                   all(b['passed'] for b in evidence['successors']))
                if ratio==0:
                    info['diff_from_B']=float(np.max(abs(y-y0)))
        yield info


def run(base,root_dir,out):
    output=private_directory(out)
    sig=fingerprints(FILES)
    prior=au.validate(read(au.OUT))
    m,meta,index=au.header(base,root_dir,rp.HB)
    require(prior['policy']==meta['weights'] and prior['accepted'] and
            digest(root_dir/rp.HB/'index.json')==prior['signature'],'Baseline archive')
    files={}
    t=time.monotonic()
    for num in [None,*DESIGN['indices']]:
        grid=DESIGN['center_ratios' if num is None else 'shock_ratios']
        for j,rec in enumerate(cases(m,num,grid)):
            path=output/f'case_{num}_{j:02d}.json'
            clean=json.loads(json.dumps(rec,allow_nan=False,default=lambda a:a.item()))
            write_json(path,clean)
            files[path.name]=digest(path)
            cur=rec.get('current',{})
            print(num,j,round(time.monotonic()-t,1),rec['ratio'],rec['passed'],
                  cur.get('E24'),cur.get('reason',rec.get('error')),rec['attempts'][rec['best']]['peak'],
                  sum(not a['passed'] for a in rec.get('successors',[])),flush=True)
    require(fingerprints(FILES)==sig,'Source drift')
    write_json(output/'index.json',dict(sha256_lf=sig,files=files,policy=meta['weights'],
               anchor_Q=float(m.c0.q),alpha=m.p.inventory_survival))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('base','root','out'):
        cli.add_argument('--'+k,type=Path,required=True)
    args=cli.parse_args()
    run(args.base,args.root,args.out)
