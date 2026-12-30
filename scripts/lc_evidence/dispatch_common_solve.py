"""One matched #803/#997 diagnostic. Only signed model inputs reach the solver."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np

from . import (dispatch_common_model as model, dispatch_dual_solve as frozen,
               dispatch_dual_pool as prior, dispatch_buffer_solve as base,
               dispatch_pool_trial as step, dispatch_industry_opening_clock as ref)
from .record import ROOT, read, fingerprints, digest, require

REG = ROOT/'references/lc_evidence_dispatch_common_trial_20261230.json'
SPEC = read(REG)
D = '2026-03'
T = 1.e-8
FILES = list(dict.fromkeys([*model.FILES,*prior.FILES,prior.PUBLIC,*frozen.FILES,
                            REG,Path(__file__).resolve()]))
canonical,plain = frozen.canonical,base.plain


def signature():
    r = SPEC
    require((r['id'],r['date'],r['pair'],r['layer'],r['opening'],r['terminal'],r['maxiter'],
             r['backtrack'],r['internal'],r['tolerance'],r['minimum'],r['levels'],r['budget_seconds'])==
            (1002,D,0,2,0,0,base.SPEC['maxiter'],base.SPEC['backtrack'],base.SPEC['target'],
             base.SPEC['tol'],step.MIN,step.LEVELS,3600) and
            (r['survival'],r['linear'],r['quadratic'],r['identity'],r['market'])==(.99,.02,.05,1.e-10,.01),
            'One diagnostic at unchanged tolerances')
    return canonical(fingerprints(FILES))


def folder(lab):
    out = lab/'下游双库存_20261230'/'matched1002'
    require(out.resolve()==out and not out.is_relative_to(ROOT),'Private diagnostic')
    return out


def inputs(lab,edition):
    old = read(prior.PUBLIC)
    prior.verify(old)
    require(prior.aggregate(lab)==old,'Old mixture incentive')
    raw = read(lab/'下游双库存_20261230'/'mixed1001'/f'{edition}.json')
    require(raw['data'][D+'_0']['failures'][0]==1,'Positive root incentive before terminal')
    t,x,v,key,identity = frozen.inputs(lab,D,edition)
    home,stamp = step.ready(lab)
    archive = step.path_for(home,D,0)
    item = read(archive/'verify.json')
    initial = item['input']
    require(all(initial[k]==v for k,v in stamp.items()) and initial['control']==identity['control']
            and (initial['date'],initial['pair'],initial['layer'])==(D,0,2),'Matching data and opening')
    _,point = step.load(archive,initial,True)
    X,V = step.read_policy(*point)
    require(np.array_equal(x[0],X[0]) and item['policy']==point[1],'Same 27 inherited states')
    info = dict(source=signature(),day=D,control=identity['control'],original=item['policy'],
                anchor=old['private'],receipt=digest(archive/'verify.json'))
    return t,X,V,key,info


def embed(core,x,v):
    t = model.Common(core)
    X,V = model.extend(x),model.extend(v)
    old = t.pool
    zero = model.Common(core,0.)
    benchmark = zero.measure(X,V)
    require(benchmark['limit']<=T,'No change to old frozen mixture')
    gap = []
    err = max(prior.peak(a-b) for a,b in zip(t.state(V),X,strict=True))
    for j in range(5):
        z = t.allocation(X[j],V[j])
        orig = old.allocation(x[j],v[j])
        err = max(err,*(prior.peak(z[k]-orig[k]) for k in orig))
        if j<4:
            child = t.allocation(X[j+1],V[j+1])
            gap.append(int((t.raw_gap(z,child)<-T).sum()))
        for scaled in (False,True):
            lhs = t.residual(X[j],V[j],V[j+1] if j<4 else None,scaled)
            rhs = old.residual(x[j],v[j],v[j+1] if j<4 else None,scaled)
            err = max(err,prior.peak(lhs[:,:32]-rhs))
    require(err<=1.e-10 and gap[0]==1,'Exact zero reversion and initial storage incentive')
    return plain(dict(identity=err,original=benchmark,negative=gap))


class Timed(model.Common):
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
            for a,w in ((x,28),(v,33)) for j,b in enumerate(a)), 'Every finite node of common stock trial')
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
    start_budget = perf_counter()
    for j in range(step.LEVELS):
        if done==1. or jump<step.MIN:
            break
        require(perf_counter()-start_budget<SPEC['budget_seconds'],'Preserve incomplete budget exit')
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


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--lab',required=True,type=lambda p:Path(p).resolve())
    lab = parser.parse_args().lab
    t,x,v,key,info = inputs(lab,'A')
    with step.pre.base.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
        solve(folder(lab),t,x,v,info)
