"""Audit frozen policies, explicitly preserving the queue in every expectation."""
import argparse
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import three_month as qp, marginal_audit as ma
from .record import digest,require

FILES = list(dict.fromkeys([*qp.FILES,*ma.FILES,Path(__file__).resolve()]))
PLAN = dict(ma.PLAN,designs=qp.CASES,second_seed=202612231251)


def audit(parent,m,x,policy,today=None):
    x = np.atleast_2d(x)
    z = policy(x) if today is None else today
    y = m.successors(x,z)
    # All decisions are evaluated in full 23-dimensional states. The inherited
    # plant-cost auditor expects the final physical field to be last month's A.
    f = policy(y.reshape(-1,m.ns))
    short = copy(m)
    short.ns = 21
    def successor(points,unused):
        require(np.array_equal(points,x[:,:21]),'Present state')
        return y[:,:,:21]
    short.successors = successor
    def reuse(points):
        require(np.array_equal(points,y[:,:,:21].reshape(-1,21)),'Future states')
        return f
    shock = (x[:,0]-x[:,21])/m.now
    expect = m.p.shock_persistence[0]*x[:,0]+m.later*shock+x[:,22]
    actual = expect[:,None]+m.now*m.primitive[0]*m.eps[:,0]
    for i,a in enumerate(parent.audit(short,x[:,:21],reuse,z)):
        raw = dict(a['raw'],arrival=float(max(abs(y[i,:,0]-actual[i]))),
                   known=float(max(abs(y[i,:,21]-expect[i]))),
                   third=float(max(abs(y[i,:,22]-m.end*shock[i]))),
                   innovation=float(abs(abs(shock[i])-m.primitive[0])))
        # Subtract the *prespecified* remaining installments from the old AR(1) residual.
        # Cross-check each corrected equation against the independent full transition.
        for j in range(len(m.eps)):
            k = f'E10_E12_E29_E30.transition_branch_{j}[0]'
            raw[k] = float(raw[k]-m.later*shock[i]-x[i,22])
            require(abs(raw[k]-(y[i,j,0]-actual[i,j]))<1.e-13,'Transition convention')
        key = max(raw,key=lambda k:abs(raw[k]))
        yield dict(a,raw=raw,binding=key,peak=abs(raw[key]))


def driver():
    mod = ma.driver()
    mod.FILES,mod.PLAN,mod.rd = FILES,PLAN,SimpleNamespace(CASES=qp.CASES)
    base = mod.au.replay
    def replay():
        r = base()
        parent = r.au
        def check(*args):
            return audit(parent,*args)
        r.au = SimpleNamespace(audit=check,two_step=parent.two_step)
        return r
    def frozen(name,root,unused):
        eng = qp.engine(name)
        path = root/name/'order6.npz'
        m = eng.load(path)
        require(len(m.real)==6,'Degree')
        mod.oi = SimpleNamespace(op=SimpleNamespace(au=SimpleNamespace(
            rat=SimpleNamespace(Frozen=qp.qp.frozen_class(eng)))))
        return m,path,digest(path)
    mod.au.replay,mod.frozen = replay,frozen
    return mod


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ('root','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--key',choices=qp.CASES,required=True)
    a = cli.parse_args()
    driver().replay(a.key,a.root,None,a.out)
