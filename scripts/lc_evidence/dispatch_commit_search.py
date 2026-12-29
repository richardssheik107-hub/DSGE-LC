"""#792. A bounded constructive search, never a nonexistence test."""
from pathlib import Path

import numpy as np

from . import dispatch_commit_margins as theory
from .record import read,require


seq = theory.seq
mod = theory.mod
old = seq.old
solver = old.solver
D = theory.D
FILES = [*theory.FILES,Path(__file__).resolve()]
BUDGET = read(theory.REG)['budget']


def maximin(rows,F,edition):
    n = rows.shape[1]+1
    tau = np.eye(1,n,n-2)[0]
    lifted = np.vstack((mod.expand(rows,n),tau-mod.expand(F,n)))
    val,p,d,stats = seq.distance.minimum(lifted,-tau,edition)
    return -val,p,d,stats


def step(x,R,J,radius):
    """A bounded step minimizing the largest linearized error. Penalize large steps."""
    n = x.size-1
    a = np.vstack((J,-J))
    A = np.vstack((np.column_stack((R[:,:-1],np.zeros((len(R),2)))),
                   np.column_stack((a[:,:-1],-np.ones(len(a)),np.zeros(len(a)))),
                   np.column_stack((np.tile(np.eye(n),(2,1))*np.repeat([1.,-1.],n)[:,None],
                                    np.zeros(2*n),-np.ones(2*n)))))
    b = -np.r_[R@x,a@x,np.zeros(2*n)]
    # Work in increments from a feasible moment. The original physical rows stay hard.
    res = solver._linear_program('inner',np.r_[np.zeros(n),1.,1.e-7],
            A_ub=A,b_ub=b,bounds=[(None,None)]*n+[(0.,None),(0.,radius)])
    return np.r_[res.x[:n],0.]


def match(c,x,physical,extended):
    F = c['F']
    count = 18 if extended else 10
    def peak(v):
        return float(np.max(abs(theory.margins(c,v)[:count])))
    errors = [peak(x)]
    moves = []
    stop = 'budget'
    if np.min(F@x)<=2.e-8:
        return x,dict(errors=errors,moves=moves,stop='boundary')
    R = np.vstack((physical,2.e-8*c['e']-F))
    for _ in range(BUDGET['steps']):
        if errors[-1]<=BUDGET['target']:
            stop = 'target'
            break
        J = theory.margins(c,x,True)[:count]
        require(np.max(abs(J@x-theory.margins(c,x)[:count]))<1.e-9,'Tangent interpolation')
        best = None
        for rad in BUDGET['step_radii']:
            try:
                d = step(x,R,J,rad)
            except solver.AcceptanceError:
                continue
            for a in BUDGET['backtrack']:
                v = x+a*d
                if np.max(R@v)>seq.TOL:
                    continue
                err = peak(v)
                if err<errors[-1] and (best is None or err<best[0]):
                    best = err,rad,a,v
                if err<=BUDGET['target']:
                    break
            if best is not None:
                break
        if best is None:
            stop = 'no_step'
            break
        err,rad,a,x = best
        moves.append([rad,a])
        errors.append(err)
    return x,dict(errors=errors,moves=moves,stop=stop)


def problem(entry,i,s,t):
    (raw,panel,box,prices,truth,_),_ = entry
    z = old.item(raw,i)
    f,h = [old.item(panel[w],i) for w in ('first','second')]
    band = old.cap.box_rows(old.item(prices,8*i+s),truth,t)
    b = mod.bundle(z,f,h,s,t,box,band)
    c = theory.coefficients(z,b)
    def replay(x,growth):
        return theory.replay(z,f,h,box,truth,s,t,growth,b,c,x)
    return z,b,c,replay


def test(problem,growth,extended,edition):
    z,b,c,replay = problem
    rows = theory.hull(z,b,growth,extended)
    proofs = {}
    out = dict(extended=extended,low=c['low'])
    if extended:
        ok,proof,stat = solver.solve(rows,edition)
        proofs['screen'] = proof
        out['screen'] = stat
        if not ok:
            return dict(out,status='outer_reject'),proofs
    value,w,y,stats = maximin(rows,c['F'],edition)
    proofs.update(center=w,dual=y)
    out.update(maximin=value,quality=stats)
    p = b['system']['rows']
    if growth:
        p = np.vstack((p,b['band']))
    x = np.r_[w[:D-1],1.]
    require(np.max(p@x)<=seq.TOL and np.min(c['F']@x)>=value-seq.TOL,'Real inputs at start')
    x,trace = match(c,x,p,extended)
    checks = replay(x,growth)
    key = 'continued' if extended else 'primary'
    proofs['x'] = x
    out.update(status='strict' if checks[key] else 'unknown',checks=checks,trace=trace)
    return out,proofs
