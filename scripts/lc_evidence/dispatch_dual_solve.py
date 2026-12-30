"""Registered double-balance pilots only. No market targets read by Newton."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np

from . import (dispatch_dual_model as model, dispatch_dual_marginal as margin,
               dispatch_buffer_solve as base, dispatch_pool_trial as step,
               dispatch_industry_opening_clock as ref)
from .record import ROOT, read, fingerprints, digest, require

FILES = list(dict.fromkeys([*model.FILES,*margin.FILES,*base.FILES,*step.FILES,
                            *ref.FILES,Path(__file__).resolve()]))
PRIMARY, DIAGNOSTIC = ref.NEW, ('2026-02','2026-03')
DAYS = PRIMARY+DIAGNOSTIC
T = 1.e-8
plain, canonical = base.plain, margin.canonical


def signature():
    r = model.SPEC
    require((r['id'], r['maxiter'], r['backtrack'], r['internal'], r['tolerance'],
             r['minimum'], r['levels']) == (997, base.SPEC['maxiter'], base.SPEC['backtrack'],
             base.SPEC['target'], base.SPEC['tol'],step.MIN,step.LEVELS)
            and tuple(r['pilot']['dates'])==PRIMARY and r['pilot']['lane']==0
            and r['tolerance']==T==step.T and r['identity']==1.e-10 and r['market']==.01,
            'Registered dual pilot only')
    return canonical(fingerprints(FILES))


def folder(lab,day):
    require(lab.is_absolute() and lab.resolve()==lab and not lab.is_relative_to(ROOT)
            and day in DAYS, 'Use a private signed case and a declared address')
    root = lab/'下游双库存_20261230'/'pilot'/day/'pair0'
    require(root.resolve()==root, 'No redirected pilot output')
    return root


def inputs(lab,day,edition):
    require(day in DAYS and edition in ('A','B'),'Registered closed cases only')
    if day in PRIMARY:
        stamp = ref.signature()
        t,x,v,key,check = ref.case.load(lab,day,0,edition,ref.folder(lab),stamp)
        signed,mark = ref.sealed(lab,day,0,stamp)
        require(check['passed'] and signed['numerical'] and signed['check']['support']
                and key['layer']==1, 'Same #875 quote-only D')
        origin = 875
    else:
        for date,k,j,t,(x,v),seal,_,key in margin.original(lab.parent.parent,edition,0,8):
            if date==day:
                require(k==0 and key['layer']==j==(2 if day=='2026-03' else 1), 'Double-row diagnostic')
                mark = canonical(seal)
                t.s = x[0][0].copy()
                origin = 607
                break
        else:
            raise ValueError('Missing registered original')
    require(np.array_equal(t.s,x[0][0]) and len(x)==len(v)==5, 'Signed D root')
    info = dict(source=signature(),day=day,lane=0,origin=origin,layer=key['layer'],control=mark)
    return t,x,v,key,info


def embed(core,x,v):
    t = model.Dual(core)
    X, V = model.extend(x), model.extend(v)
    original = core.measure(x,v)
    zero = model.Dual(core,0.)
    require(max(original['limit'],zero.measure(X,V)['limit'])<=T, 'Original D at both endpoints')
    peak = 0.
    cells = []
    for j in range(5):
        z = t.allocation(X[j],V[j])
        a = core.allocation(x[j],v[j])
        peak = max(peak,*(np.max(abs(a[k]-z[k])) for k in a))
        if j==4:
            for s in (False,True):
                leaf = t.residual(X[j],V[j],scaled=s)
                peak = max(peak,abs(leaf[:,:32]-core.residual(x[j],v[j],scaled=s)).max())
            continue
        child = t.allocation(X[j+1],V[j+1])
        rhs = core.allocation(x[j+1],v[j+1])
        peak = max(peak,abs(t.move(X[j],z).reshape(-1,29)-X[j+1]).max())
        for s in (False,True):
            lhs = t.equations(X[j],z,child,s)[:,:32]
            peak = max(peak,abs(lhs-core.equations(x[j],a,rhs,s)).max())
        g = t.raw_gap(z,child)
        spread = z['buyer_value'][:,1]-z['buyer_value'][:,0]
        cells.append(dict(count=(g < -T).sum(0), low=g.min(0),
                          contract_expensive=int(((g[:,1] < -T)&(spread>T)).sum())))
    require(peak<=1.e-10, 'No error in D fallback or original equations')
    return plain(dict(base=original,identity=float(peak),gaps=cells))


class Timed(model.Dual):
    """Measure each operation with the existing descent rule unchanged."""
    def __init__(self,core,level):
        super().__init__(core,level)
        self.timers = {k:0. for k in ('direction','trial','residual')}

    def _time(self,key,fn,args):
        start = perf_counter()
        try:
            return fn(*args)
        finally:
            self.timers[key] += perf_counter()-start

    def measure(self,*args):
        return self._time('residual',super().measure,args)

    def trial(self,*args):
        return self._time('trial',super().trial,args)

    def eliminate(self,*args):
        return self._time('direction',super().eliminate,args)


def archive(path,x,v):
    require(len(x)==len(v)==5 and all(b.shape==(8**j,w) and np.isfinite(b).all()
            for a,w in ((x,29),(v,34)) for j,b in enumerate(a)), 'Every finite node of dual trial')
    with path.open('xb') as f:
        np.savez(f,**{tag+str(j):a for tag,L in zip('xv',(x,v)) for j,a in enumerate(L)})
    return digest(path)


def solve(out,core,x,v,info):
    out.mkdir(parents=True,exist_ok=True)
    require(not any(out.iterdir()),'Retain every old attempt')
    fallback = embed(core,x,v)
    ref.save(out/'initial.json',dict(input=info,embedding=fallback))
    done,jump = 0.,1.
    controls = model.extend(v)
    tape = []
    for j in range(step.LEVELS):
        if done==1. or jump<step.MIN:
            break
        path = out/f'level{j:02d}.json'
        r = dict(input=info,from_level=done,trial=done+jump,jump=jump,passing=False)
        t = Timed(core,done+jump)
        start = perf_counter()
        try:
            X,V,log = base.correct(t,t.state(controls),controls)
            gap = max(float(abs(a-b).max()) for a,b in zip(X,t.state(V),strict=True))
            limit = float(t.measure(X,V)['limit'])
        except step.NUMERICAL as exc:
            r.update(reason=f'{type(exc).__name__}: {exc}')
        else:
            r.update(**log,states=gap,limit=limit,passing=max(limit,gap)<=T,
                     policy=archive(path.with_suffix('.npz'),X,V))
            if r['passing']:
                controls = V
        r.update(seconds=perf_counter()-start,timers=t.timers)
        ref.save(path,plain(r))
        done,jump = step.next_step(done,jump,r['passing'])
        tape.append(digest(path))
        print(info['day'],j,done,jump,r.get('limit'),r['reason'],r['seconds'],flush=True)
    require(signature()==info['source'], 'Same source throughout')
    ref.save(out/'solve.json',dict(input=info,achieved=done,levels=tape,initial=digest(out/'initial.json')))
    step.load(out,info)


def main():
    p = ArgumentParser()
    p.add_argument('--lab',type=lambda s:Path(s).resolve(),required=True)
    p.add_argument('--day',choices=DAYS,required=True)
    args = p.parse_args()
    root = folder(args.lab,args.day)
    t,x,v,key,info = inputs(args.lab,args.day,'A')
    print(args.day,info,flush=True)
    with margin.pre.legacy.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
        solve(root,t,x,v,info)


if __name__=='__main__':
    main()
