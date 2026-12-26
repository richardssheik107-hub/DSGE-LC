"""#532: solve one more endogenous decision with a measured end-of-month balance."""
import argparse
from datetime import datetime
from pathlib import Path
import numpy as np

from . import delivery_horizon_signs as h
from .record import (ROOT, read, digest, require, fingerprints, private_directory, write_json)

a,b,rr = h.a,h.b,h.cv.rr
REG = ROOT/'references/lc_evidence_delivery_history_20261226.json'
P = read(REG)
FILES = list(dict.fromkeys([*h.FILES,REG,Path(__file__).resolve()]))
DENOMS = ('ratio','level')


def target(t,state,w,r,denom):
    """Inventory is physical end stock; J is free inventory BEFORE the root."""
    require(denom in DENOMS and np.isfinite(r) and r>0.,'Registered positive survey ratio')
    z = t.allocation(state,w)
    q = z['q'][0] if denom=='ratio' else t.m.c0.q
    return z['physical'][0]-r*q,q


def gradient(t,x,v,r,denom):
    """Matching derivative from positive control levels, before state feedback."""
    m = t.m
    values = m.positive_anchor*np.exp(v[0,:24])
    du = np.zeros(32)
    du[17] = values[17]
    du[2] = m.e*(1.-m.late)*values[2]/m.loss
    if denom=='ratio':
        du[0] = -r*values[0]
    return du


def schur(t,x,v,update,r,denom):
    step = P['step']
    g,D = update[0]
    base = target(t,x[0],v[0],r,denom)[0]
    extra = np.zeros_like(x[0])
    extra[0,18] = 1.
    forcing = target(t,x[0],v[0]+1j*step*g,r,denom)[0].imag/step
    du = D[:,:,18]
    slope = target(t,x[0]+1j*step*extra,v[0]+1j*step*du,r,denom)[0].imag/step
    analytical = gradient(t,x[0],v[0],r,denom)
    rr.close(np.array([forcing,slope]),np.array([analytical@g[0],analytical@du[0]]),1.e-10)
    require(np.isfinite(slope) and abs(slope)>1.e-11,'Ill-conditioned inventory equation')
    change = -(base+forcing)/slope
    require(np.isfinite(change),'Nonfinite inventory step')
    return float(change),float(slope)


def proposal(t,x,v,update,step,alpha):
    X = [x[0].copy()]
    X[0][0,18] += alpha*step
    require(X[0][0,18]>=0.,'Negative opening inventory')
    V = []
    for j,(g,D) in enumerate(update):
        w = v[j]+alpha*g+np.einsum('nas,ns->na',D,X[j]-x[j])
        V.append(w)
        if j<len(v)-1:
            X.append(t.move(X[j],t.allocation(X[j],w)).reshape(-1,t.ns))
    return X,V


def score(t,x,v,r,denom):
    gap,den = target(t,x[0],v[0],r,denom)
    require(den>0. and np.isfinite(gap),'Finite inventory condition')
    norm = t.measure(x,v)
    border = max(abs(gap),abs(gap/den),abs(gap/t.m.c0.q))
    return dict(raw=float(gap),ratio=float(gap/den),scaled=float(gap/t.m.c0.q),
                root=norm['limit'],limit=max(border,norm['limit']),merit=max(border,norm['merit']))


def solve(t,x,v,r,denom):
    t.s = x[0][0].copy()
    now = score(t,x,v,r,denom)
    t.trace = [dict(alpha=0.,**now)]
    for i in range(P['iterations']):
        if now['limit']<=P['internal']:
            break
        update = t.eliminate(x,v)
        delta,slope = schur(t,x,v,update,r,denom)
        for j in range(P['backtrack']+1):
            alpha = 2.**(-j)
            try:
                y,w = proposal(t,x,v,update,delta,alpha)
                t.s = y[0][0].copy()
                check = score(t,y,w,r,denom)
            except (ArithmeticError,RuntimeWarning,ValueError):
                continue
            if check['merit']<now['merit']:
                now,x,v = check,y,w
                t.trace.append(dict(alpha=alpha,slope=slope,**check))
                print('step',i+1,alpha,now['limit'],datetime.now().isoformat(),flush=True)
                break
        else:
            break
        del update
    t.s = x[0][0].copy()
    return x,v


def inspection(t,x,v,r,denom):
    t.s = x[0][0].copy()
    start = (t.s[18]+t.m.e*t.s[19]/t.m.loss)/t.m.c0.q
    rr.close(t.s,b.inherited(t,start,0),1.e-11)
    stats = b.audit(t,x,v,start,0)
    measures = score(t,x,v,r,denom)
    margins = a.s.d.margins(t,x,v)
    valid = a.s.d.accepted(stats,measures['limit']) and measures['limit']<=P['required']
    valid = valid and all(not (z['nonpositive'] or z['over']) for z in margins)
    return dict(passed=bool(valid),start=float(start),scan=stats,scores=measures,margins=margins)


def initialize(study,base,ix,mode,edition):
    require(P['id']==532 and P['depth']==5 and P['internal']==b.K['internal'] and
            P['required']==b.K['raw']==b.K['normalized'],'Original tolerances')
    _,info = a.setup(study,base,edition,ix,mode)
    t,values = b.construct(study,edition,ix,mode,5)
    t.s = t.center.copy()
    xx = b.states(t,values)
    z = t.allocation(xx[0],values[0])
    check = {k:score(t,xx,values,float(z['physical'][0]/den),k)['limit']
             for k,den in zip(DENOMS,[z['q'][0],t.m.c0.q],strict=True)}
    require(max(check.values())<=P['required'],'Recovery at original positive control')
    stamp = dict(ix=ix,mode=mode,origin=t.origin,policy=t.artifact,leaf=h.certificate(t,base),
                 rules=rr.position(t),sha256_lf=fingerprints(FILES),positive=check)
    return t,info,stamp,xx,values


def root_folder(dest,ix,mode,denom):
    return dest/f'i{ix}_{mode}'/denom


def load(t,where,note):
    p = where/'solution.npz'
    require(note['artifact']==digest(p),'Saved solution')
    with np.load(p,allow_pickle=False) as data:
        require(set(data.files)=={q+str(j) for j in range(6) for q in 'xv'},'Full path')
        x,v = [[data[q+str(j)] for j in range(6)] for q in 'xv']
    t.s = x[0][0].copy()
    for actual,rebuilt in zip(x,b.states(t,v),strict=True):
        rr.close(actual,rebuilt,1.e-11)
    return x,v


def attempt(t,where,key,x,v,r,denom):
    private_directory(where)
    note = dict(key=key,passed=False)
    t.trace = []
    try:
        with np.errstate(all='raise',under='ignore'):
            with h.speed.accelerated(t) as counters:
                y,w = solve(t,x,v,r,denom)
            note['counters'] = counters
            note['artifact'] = a.s.deep.snapshot(where/'solution.npz',y,w)
            note.update(inspection(t,y,w,r,denom))
    except (ArithmeticError,AssertionError,RuntimeWarning,ValueError,np.linalg.LinAlgError) as exc:
        note.update(failure=type(exc).__name__,detail=str(exc)[:250])
    note['trace'] = t.trace
    write_json(where/'audit.json',note)
    return note


def run(study,base,dest,ix,mode,denom,resume=False):
    folder = root_folder(dest,ix,mode,denom)
    require(folder.resolve().is_relative_to(base.resolve()) and not folder.resolve().is_relative_to(ROOT)
            and (resume or not folder.exists()) and not (folder/'index.json').exists(),'Fresh private run')
    t,info,stamp,x,v = initialize(study,base,ix,mode,'A')
    entries = []
    previous = t.origin
    for month in sorted(info,key=lambda m:(info[m]['amount'],m)):
        item = info[month]
        r = item['amount']
        key = dict(**stamp,month=month,dates=item['dates'],amount=r,previous=previous,denom=denom)
        p = folder/month
        if not (resume and (p/'audit.json').exists()):
            attempt(t,p,key,x,v,r,denom)
        note = read(p/'audit.json')
        require(note['key']==key,'No substituted attempt')
        if note['passed']:
            x,v = load(t,p,note)
            previous = note['artifact']
        entries.append(dict(month=month,passed=note['passed'],receipt=digest(p/'audit.json')))
        print('record',ix,mode,denom,month,note['passed'],note.get('failure',''),flush=True)
    require(stamp['sha256_lf']==fingerprints(FILES),'Stable source')
    write_json(folder/'index.json',dict(**stamp,denom=denom,entries=entries))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('study','base','dest'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--ix',type=int,choices=(1,3),required=True)
    cli.add_argument('--mode',choices=('free','near'),required=True)
    cli.add_argument('--denom',choices=DENOMS,required=True)
    cli.add_argument('--resume',action='store_true')
    run(**vars(cli.parse_args()))
