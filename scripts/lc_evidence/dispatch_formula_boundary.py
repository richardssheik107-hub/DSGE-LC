"""#940. Terminal worker constraint, keeping #937 endpoints as starts only."""
from pathlib import Path

import numpy as np

from . import dispatch_formula_gate as gate
from .record import ROOT, VERIFY, digest, read, require, fingerprints

p = gate.p
ref,f = p.ref,p.f
REG = ROOT/'references/lc_evidence_dispatch_formula_boundary_20261230.json'
PUBLIC = VERIFY/REG.name
FILES = list(dict.fromkeys([*gate.FILES,gate.PUBLIC,REG,Path(__file__).resolve()]))


def signature():
    a = read(REG)
    require(a['id']==940 and tuple(a['cases'])==ref.NEW and a['pair']==0 and a['tolerance']==p.TOL
            and all(a[k]==p.solver.pre.previous.SPEC[k] for k in ('target','maxiter','backtrack')),
            'Worker closure at the registered cases')
    gate.verify(read(gate.PUBLIC))
    return gate.marks.canonical(fingerprints(FILES))


def project(room,delta,scale):
    return np.where(room.real/scale<delta.real,room/scale,delta)


class Boundary(f.m.Formula):
    def residual(self,x,v,child=None,scaled=True):
        r = super().residual(x,v,child,scaled)
        if child is None:
            require(3+list(self.core.fixed).index(10)==10 and self.core.closure=='worker',
                    'Only financial target at terminal')
            room = self.allocation(x,v)['next_bonds'][:,0]-self.m.p.debt_floors[0]
            r = r.astype(np.result_type(r,room),copy=True)
            r[:,10] = project(room,r[:,10],self.m.c0.output)
        return r


def folder(lab):
    return f.folder(lab).parent/'worker'


def load(lab,day,edition):
    require(day in ref.NEW,'Retain both original cases')
    path = p.folder(lab)/day/'pair0'
    prev = read(path/'verify.json')
    require(prev['achieved']==1. and not prev['numerical'] and
            prev['input']['source']==p.signature() and prev['input']['day']==day
            and prev['input']['lane']==0,'Only refused full estimates')
    _,best = p.inspect(path,prev['input'])
    require(best[1]==prev['policy'],'Same failed seed')
    t,x,v,key,review = ref.case.load(lab,day,0,edition,ref.folder(lab),ref.signature())
    require(review['passed'],'D reference')
    proof = dict(source=signature(),day=day,seed=best[1],earlier=digest(path/'verify.json'))
    return proof,t,x,v,key,p.solver.read_policy(*best)


def solve(lab,day):
    from time import perf_counter
    root = folder(lab)/day
    root.mkdir(parents=True,exist_ok=False)
    proof,t,x,v,key,(X,V) = load(lab,day,'A')
    with ref.case.case.original.model.installed(t,'both'),np.errstate(all='raise',under='ignore'):
        zero = Boundary(t,0.,p.screen.SHARE)
        err = f.u.error(f.gl.residual(t,x,v),f.gl.residual(zero,x,v))
        require(err==0. and zero.measure(x,v)['limit']<=p.TOL,'D slack at both worker references')
        alt = Boundary(t,1.,p.screen.SHARE)
        init = float(alt.measure(X,V)['limit'])
        require(init>p.TOL,'Uncorrected study kept')
        start = perf_counter()
        result = dict(proof=proof,init=init,reversion=err,solved=False)
        try:
            Y,W,log = p.solver.pre.previous.correct(alt,alt.state(V),V)
            check = alt.measure(Y,W)
        except p.solver.NUMERICAL as exc:
            result['error'] = f'{type(exc).__name__}: {exc}'
        else:
            result.update(limit=float(check['limit']),solved=bool(check['limit']<=p.TOL),
                          history=log,policy=p.solver.archive(root/'policy.npz',Y,W))
        result['seconds'] = perf_counter()-start
        require(proof['source']==signature(),'Unchanged worker rule')
        p.seal(root/'solve.json',p.plain(result))
        print(day,result['solved'],result.get('limit'),flush=True)


if __name__=='__main__':
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument('--lab',type=lambda q:Path(q).resolve(),required=True)
    a.add_argument('--day',choices=ref.NEW,required=True)
    opts = a.parse_args()
    solve(opts.lab,opts.day)
