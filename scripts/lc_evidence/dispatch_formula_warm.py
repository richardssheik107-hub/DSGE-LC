"""Reuse #654 at the unchanged projected endpoints, with independent replay."""
from pathlib import Path
from time import perf_counter

import numpy as np

from . import dispatch_formula_boundary as b, dispatch_warm_start as cold
from .record import ROOT, VERIFY, read, require, fingerprints, digest

p,ref = b.p,b.ref
REG = ROOT/'references/lc_evidence_dispatch_formula_warm_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*b.FILES,*cold.FILES,REG,Path(__file__).resolve()]))


def signature():
    r = read(REG)
    require(r['id']==941 and r['pair']==0 and tuple(r['fixed'])==ref.NEW
            and r['internal']==cold.TOL and r['tol']==p.TOL and r['iter']==18
            and r['backtrack']==10,'Exact initializer')
    return b.gate.marks.canonical(fingerprints(FILES))


def folder(lab):
    return b.folder(lab).parent/'warm'


def inputs(lab,day,edition):
    proof,t,x,v,key,(X,V) = b.load(lab,day,edition)
    path = b.folder(lab)/day/'solve.json'
    prior = read(path)
    require(prior['proof']==proof and not prior['solved'] and
            prior['history']['reason']=='no descent' and
            prior['policy']==digest(path.with_name('policy.npz')),'Original failure kept')
    return dict(source=signature(),day=day,initial=proof,previous=digest(path)),t,key,(x,v),(X,V)


def initialize(t,X,V):
    last,info = cold.initialize(t,X[-1],V[-1])
    return [*V[:-1],last],info


def solve(lab,day):
    proof,t,key,_,(X,V) = inputs(lab,day,'A')
    root = folder(lab)/day
    root.mkdir(parents=True,exist_ok=False)
    with ref.case.case.original.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
        alt = b.Boundary(t,1.,p.screen.SHARE)
        start = perf_counter()
        W,info = initialize(alt,X,V)
        print(day,info,flush=True)
        log = dict(proof=proof,warm=info,solved=False,seconds_init=perf_counter()-start)
        if info['converged']:
            init = p.solver.archive(root/'initial.npz',X,W)
            log.update(start=init)
            try:
                Y,U,record = p.solver.pre.previous.correct(alt,alt.state(W),W)
                check = alt.measure(Y,U)
                gap = float(max(abs(a-bb).max() for a,bb in zip(alt.state(U),Y,strict=True)))
            except p.solver.NUMERICAL as exc:
                log['error'] = f'{type(exc).__name__}: {exc}'
            else:
                log.update(limit=float(check['limit']),states=gap,solved=bool(max(check['limit'],gap)<=p.TOL),
                           history=record,policy=p.solver.archive(root/'policy.npz',Y,U))
        log['seconds'] = perf_counter()-start
        require(proof['source']==signature(),'Stable program')
        p.seal(root/'solve.json',p.plain(log))
        print(day,log['solved'],log.get('limit'),flush=True)


if __name__=='__main__':
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument('--lab',type=lambda q:Path(q).resolve(),required=True)
    a.add_argument('--day',choices=ref.NEW,required=True)
    args = a.parse_args()
    solve(args.lab,args.day)
