"""Joint independent-activation and scheduled-demand verification in original coordinates."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import plant_audit as pa, plant_queue as pq, three_month_audit as ta
from .record import digest,require

FILES = list(dict.fromkeys([*pa.FILES,*pq.FILES,*ta.FILES,Path(__file__).resolve()]))
PLAN = dict(ta.PLAN,designs={k:pq.CASES[k] for k in pq.SOLVE})


def audit(m,x,policy,today=None):
    x = np.atleast_2d(x)
    news = (x[:,0]-x[:,23])/m.now
    predictable = m.p.shock_persistence[0]*x[:,0]+m.later*news+x[:,24]
    branches = predictable[:,None]+m.now*m.primitive[0]*m.eps[:,0]
    z = policy(x) if today is None else today
    states = m.successors(x,z)
    require(states.shape==(len(x),16,25) and np.isfinite(states).all(),'Full branches')
    for i,item in enumerate(pa.audit(m,x,policy,z)):
        raw = dict(item['raw'],arrival=float(max(abs(states[i,:,0]-branches[i]))),
                   known=float(max(abs(states[i,:,23]-predictable[i]))),
                   third=float(max(abs(states[i,:,24]-m.end*news[i]))),
                   innovation=float(abs(abs(news[i])-m.primitive[0])))
        # The plant auditor uses a one-date demand AR. Remove only the known
        # increments and verify every residual independently against the full queue.
        for j in range(16):
            k = f'E10_E12_E29_E30.transition_branch_{j}[0]'
            raw[k] = float(raw[k]-m.later*news[i]-x[i,24])
            require(abs(raw[k]-(states[i,j,0]-branches[i,j]))<1.e-13,'Transition definition')
        key = max(raw,key=lambda k:abs(raw[k]))
        yield dict(item,raw=raw,binding=key,peak=abs(raw[key]))


def driver():
    mod = pa.driver()
    mod.FILES,mod.PLAN,mod.rd = FILES,PLAN,SimpleNamespace(CASES=PLAN['designs'])
    base = mod.au.replay
    def replay():
        r = base()
        r.au = SimpleNamespace(audit=audit,two_step=r.au.two_step)
        return r
    def frozen(key,root,unused):
        eng = pq.engine(key)
        path = root/key/'order6.npz'
        m = eng.load(path)
        require(len(m.real)==6,'Degree')
        mod.oi = SimpleNamespace(op=SimpleNamespace(au=SimpleNamespace(
            rat=SimpleNamespace(Frozen=pa.qp.frozen_class(eng)))))
        return m,path,digest(path)
    mod.au.replay,mod.frozen = replay,frozen
    return mod


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--key',choices=pq.SOLVE,required=True)
    for a in ['root','out']:
        p.add_argument('--'+a,type=Path,required=True)
    args = p.parse_args()
    driver().replay(args.key,args.root,None,args.out)
