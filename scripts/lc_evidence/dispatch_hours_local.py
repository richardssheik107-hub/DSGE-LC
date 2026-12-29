"""Conditional local responses to first-month news about running hours.

The state of each original parent is fixed. Every one of the eight first
children can carry a different notice. Later decisions depend on their
actual histories. The 24 basis vectors are not 24 extra shocks.
"""
from pathlib import Path
import time

import numpy as np

from . import dispatch_hours as h, dispatch_tangent as tan
from . import dispatch_industry_opening_clock as ref
from .record import read, require, digest

SOURCE = Path(__file__).resolve()
TOL = 1.e-8
STEPS = (1.e-4, 5.e-5)
KINDS = (1, 2, 3)
KEYS = ref.curve.OBS + ('sc', 'mica', 'salt')


def allocate(t, x, v, j, schedule):
    z = t.allocation(x, v)
    if j in KINDS:
        return h.technology(t.m, z, h.at(schedule, j))
    return z


def residual(t, x, v, schedule):
    """Evaluate the 32 rows without regenerating any inherited state."""
    z = [allocate(t, a, b, j, schedule) for j,(a,b) in enumerate(zip(x,v,strict=True))]
    eq = [t.equations(x[j], z[j], z[j+1], True) for j in range(4)]
    eq.append(t.residual(x[4], v[4]))
    link = [x[j+1]-t.move(x[j], z[j]).reshape(-1, t.ns) for j in range(4)]
    return tan.Residual(eq, link)


def peak(col):
    return float(max(np.max(abs(a)) for arr in col for a in arr))


def compare(u,v):
    return float(max(np.max(abs(a-b)) for x,y in zip(u,v,strict=True)
                     for a,b in zip(x,y,strict=True)))


def observe(t, x, v, schedule):
    # First ten entries are levels or functions of original controls at
    # the supplied states. Only the last three have direct slot dependence.
    before = ref.curve.observe(t, x, v, 1)
    z = allocate(t, x[1], v[1], 1, schedule)
    home = t.allocation(x[0], v[0])
    by = [np.log(z['q_'+k]/home['q_'+k]) for k in h.ROUTES]
    return np.column_stack([before,*by])


def pulse(i):
    a = np.zeros((3,8))
    a.flat[i] = 1.
    return a

def forcing(t,x,v):
    """Support of a pulse is two adjacent equation blocks and one transition."""
    xc,vc = ([u.astype(complex) for u in a] for a in (x,v))
    base = [allocate(t,a,b,j,np.zeros((3,8))) for j,(a,b) in enumerate(zip(xc,vc,strict=True))]
    result = []
    for i in range(24):
        j = 1+i//8
        z = allocate(t,xc[j],vc[j],j,1j*tan.STEP*pulse(i))
        f = tan.Residual([np.zeros_like(a) for a in v],[np.zeros_like(a) for a in x[1:]])
        f.eq[j-1] = t.equations(xc[j-1],base[j-1],z,True).imag/tan.STEP
        f.eq[j] = t.equations(xc[j],z,base[j+1],True).imag/tan.STEP
        f.transition[j] = -t.move(xc[j],z).reshape(-1,t.ns).imag/tan.STEP
        tan._forcing(t,f,4)
        result.append(f)
    return result

def directions(t,x,v,columns):
    """Same Schur elimination as #735, sharing one factorization across 24 RHS."""
    n = len(columns)
    require(n==24 and tan._layout(t,x,v)==4, 'Exactly 24 columns')
    seed = np.eye(t.ns+t.nu+n,t.ns+t.nu)*(1j*tan.STEP)
    rules = [None]*5
    with tan.parallel._single_thread(), np.errstate(all='raise',under='ignore'):
        for j in range(4,-1,-1):
            m = len(x[j])
            rule = np.empty((m,t.nu,t.ns+n))
            child = None if j==4 else rules[j+1]
            chunk = max(1,(3600 if child is None else 512)//len(seed))
            for start in range(0,m,chunk):
                rows = slice(start,min(m,start+chunk))
                rule[rows] = tan._block(t,x,v,j,rows,seed,child,columns)
            require(np.isfinite(rule).all(),'Finite H response')
            rules[j] = rule
        return tan._forward(t,x,v,rules,columns,np.zeros((n,t.ns)))


def direct(t,x,v,i,dx,dv):
    """Evaluate J·d together with the actual perturbation, without building J."""
    q = 1j*tan.STEP
    X,V = [[a+q*b for a,b in zip(y,dy,strict=True)] for y,dy in ((x,dx),(v,dv))]
    rhs = residual(t,X,V,q*pulse(i))
    return float(max(np.max(abs(a.imag))/tan.STEP for arr in rhs for a in arr))

def measurements(t,x,v,i,dx,dv):
    changes,partial = [],[]
    for e in STEPS:
        pair,pinned = [],[]
        for step in (e,-e):
            X,V = [[a+step*b for a,b in zip(y,dy,strict=True)]
                   for y,dy in ((x,dx),(v,dv))]
            shift = step*pulse(i)
            pair.append(observe(t,X,V,shift))
            pinned.append(observe(t,x,v,shift))
        changes.append((pair[0]-pair[1])/(2*e))
        partial.append((pinned[0]-pinned[1])/(2*e))
    legs = ref.curve.independent.calc(t,x,v,1,dx,dv,'effective_hours')
    err = max(np.max(abs(changes[-1][:,8:10]-legs)), np.max(abs(changes[0]-changes[1])),
              np.max(abs(partial[0]-partial[1])))
    require(err<1.e-6 and np.max(abs(partial[-1][:,:10]))<1.e-10, 'Observable derivative')
    return changes[-1], partial[-1], float(err)


def nesting(t,x,v):
    zeros = np.zeros((3,8))
    delta = compare(tan.residual(t,x,v),residual(t,x,v,zeros))
    old = t.measure(x,v)
    z = observe(t,x,v,zeros)
    for j in KINDS:
        before = t.allocation(x[j],v[j])
        after = allocate(t,x[j],v[j],j,zeros)
        delta = max(delta, max(float(np.max(abs(before[k]-after[k]))) for k in before))
    require(delta<=1.e-10 and old['limit']<=TOL,'D fallback')
    return z,delta

def pair(lab,day,k,ed,cache):
    """A solves once. B uses another archive and the saved directions directly."""
    require(day in ref.NEW and k in range(8) and ed in ('A','B'), 'Fixed review cases')
    start = time.monotonic()
    signature = ref.signature()
    t,x,v,key,review = ref.case.load(lab,day,k,ed,ref.folder(lab),signature)
    signed,_ = ref.sealed(lab,day,k,signature)
    require(review['passed'] and signed['numerical'] and signed['check']['support'],
            'Both collateral roots and supported baseline')
    with ref.case.case.original.model.installed(t,'both'):
        levels,err = nesting(t,x,v)
        require(np.max(abs(levels[:,:10]-np.array(signed['check']['values'])))<1.e-10,
                'Original matched statistics')
        first = time.monotonic()
        if ed=='A' and not cache.exists():
            dr = directions(t,x,v,forcing(t,x,v))
            data = {prefix+str(j):np.array([z[i][j] for z in dr])
                    for i,prefix in enumerate(('x','v')) for j in range(5)}
            with cache.open('xb') as f:
                np.savez(f,**data)
        else:
            with np.load(cache,allow_pickle=False) as f:
                layers = [[f[prefix+str(j)] for j in range(5)] for prefix in ('x','v')]
            dr = [tuple([a[i] for a in layer] for layer in layers) for i in range(24)]
        second = time.monotonic()
        cj,outputs,part,diff = [],[],[],[]
        for i,(dx,dv) in enumerate(dr):
            require(np.all(dx[0]==0.),'No updated root state')
            cj.append(direct(t,x,v,i,dx,dv))
            total,partial,gap = measurements(t,x,v,i,dx,dv)
            outputs.append(total)
            part.append(partial)
            diff.append(gap)
        require(max(cj)<=TOL,'Equation or transition tangent')
        body = dict(base=levels.tolist(),total=np.array(outputs).tolist(),pinned=np.array(part).tolist(),
                    error=err,linear=max(cj),steps=max(diff),directions=digest(cache),
                    signed=signature,source=ref.curve.basis.canonical([digest(SOURCE),digest(h.SOURCE)]))
        return body,dict(load=first-start,compute=second-first,audit=time.monotonic()-second)


def folder(lab):
    require(lab.is_absolute() and not lab.resolve().is_relative_to(ref.ROOT), 'Private run')
    return lab/'结构续验_20261230'/'H'


def run(lab, day, k):
    dest = folder(lab)
    dest.mkdir(parents=True, exist_ok=True)
    pilot = (day,k)==(ref.NEW[0],0)
    name = f'{day}_{k}'
    path = dest/('pilot.npz' if pilot else name+'.npz')
    costs = {}
    for ed in ('A','B'):
        row,costs[ed] = pair(lab,day,k,ed,path)
        ref.save(dest/(name+ed+'.json'),row)
        print(day,k,ed,row['linear'],row['error'],costs[ed],flush=True)
    require(read(dest/(name+'A.json'))==row,'Dual inputs agree')


if __name__=='__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--lab',type=lambda a:Path(a).resolve(),required=True)
    p.add_argument('--day',choices=ref.NEW,required=True)
    p.add_argument('--lane',type=int,choices=range(8),required=True)
    args = p.parse_args()
    run(args.lab,args.day,args.lane)

