"""Can static coverage and a fixed waiting distribution fix the inventory moments?

The candidate accounting layer is outside the equilibrium. A delivered but
unsettled tonne never becomes saleable or a second physical delivery.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from . import marginal_timing as mt
from .record import (VERIFY,check_hashes,close,fingerprints,finish,private_directory,read,
                     require,write_json)

mn,mw = mt.mn,mt.mw
dj = mn.ms.dj
FILES = [*mt.FILES,mt.OUT,Path(__file__).resolve()]
OUT = VERIFY/'lc_evidence_settlement_bridge_20261223.json'
PLAN = dict(modes=dict(custody=[0,0],toll3=[3,0],toll6=[6,0],all6=[6,6]),
            markets=mt.jc.SOURCES,origin='At the anchor, reported stocks divided by output equal '
            'the corresponding 17-month average. Allow nonnegative constant unobserved balances. '
            'Include all free goods and any 0-100% of prepaid goods. Independently monotone '
            'unsettled fractions for delivered toll and other output. No endogenous feedback.',
            keys=['ratio_upper','p_min','p_max','q_min','q_max','cross_distance'],
            target='ratio=sd(S)/sd(Q). P and Q projections both divided by sd(Q). '
                   'Each closure is a necessary test on the centered expected sample moments.',
            horizon=69,window=[53,69],tolerance=1.e-9)


def values(m,x):
    # Levels in units of steady Q, not surveys measured in tonnes.
    Q,I,C = m.c0.q,m.c0.inventory,m.c0.commitment
    E = m.e*C/m.loss
    S = (I+E)/Q
    # Differenced impact kernels on the same dates as the stock survey.
    p,q,s,_,_,i,c,_,due,*_ = mn.ms.dm.dt.changes(x,53,69)
    prior = mn.ms.dm.dt.changes(x,53,69,1)
    free = I/Q*i
    reserved = E/Q*((1-m.late)*c+m.late*prior[6])
    close(abs(free+reserved-S*s).max(),0.,1.e-12)
    delivery = 1-(1-m.loss)*S
    tolled = m.tau*C/Q
    mass = [I/Q,E/Q]
    rows = [free,reserved]
    ds = [mn.ms.dm.dt.changes(x,53,69,j) for j in range(7)]
    toll = [tolled*ds[j][8] for j in range(6)]
    other = [ds[j][1]+S*(m.loss*ds[j+1][2]-ds[j][2])-toll[j] for j in range(6)]
    require(min(delivery-tolled,tolled)>0.,'Flows')
    mass += [tolled]*6+[delivery-tolled]*6
    rows.extend(toll+other)
    return np.array(mass),np.vstack(rows),p,q


def vertices(k,h):
    # The vertices of a decreasing sequence between zero and one are prefixes.
    return np.array([[1.,flag,*[float(j<u) for j in range(6)],*[float(j<v) for j in range(6)]]
                     for flag,u,v in product([0.,1.],range(k+1),range(h+1))])


def clipped(mass,W,target):
    # The intersection of a polytope and one half-space consists of surviving
    # vertices and edge intersections. Including all chords only adds feasible points.
    s = W@mass
    lo,hi = np.flatnonzero(s<=target),np.flatnonzero(s>target)
    require(len(lo)>0,'No baseline')
    if not len(hi):
        return W
    i,j = np.meshgrid(lo,hi,indexing='ij')
    i,j = i.ravel(),j.ravel()
    alpha = (target-s[i])/(s[j]-s[i])
    more = W[i]+alpha[:,None]*(W[j]-W[i])
    close(abs(more@mass-target).max(),0.,1.e-11)
    return np.vstack([W[lo],more])


def distance(coords,at):
    # Euclidean distance to a 2D convex hull, including segments and singletons.
    pts = np.unique(coords,axis=0)
    if len(pts)==1:
        return float(np.linalg.norm(pts[0]-at))
    if np.linalg.matrix_rank(pts-pts[0],tol=1.e-12)<2:
        d = pts[np.argmax(np.linalg.norm(pts-pts[0],axis=1))]-pts[0]
        edge = pts[np.argsort(pts@d)[[0,-1]]]
    else:
        hull = ConvexHull(pts)
        if max(hull.equations[:,:2]@at+hull.equations[:,2])<1.e-12:
            return 0.
        edge = pts[hull.vertices]
    line = np.roll(edge,-1,axis=0)-edge
    length = np.sum(line**2,axis=1)
    fraction = np.divide(np.sum((at-edge)*line,axis=1),length,out=np.zeros(len(line)),where=length>0)
    near = edge+line*np.clip(fraction,0.,1.)[:,None]
    ans = near[np.argmin(np.linalg.norm(near-at,axis=1))]
    require(max((pts-ans)@(at-ans))<1.e-8,'Projection inequality')
    return float(np.linalg.norm(ans-at))


def bounds(W,gram,proj,mean,aim):
    G = W/mean
    vol = np.einsum('ij,ij->i',G@gram,G)
    require(vol.min()>=-1.e-11,'Variance')
    z = G@proj
    return [float(np.sqrt(vol.max())),float(min(z[:,0])),float(max(z[:,0])),
            float(min(z[:,1])),float(max(z[:,1])),distance(z,aim)]


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==mn.PLAN['names'] and
            v['observed']==targets(),'Scope')
    for tech,case in v['cases'].items():
        require(len(case)==len(mt.PLAN['spec']),'Timing')
        for item in case:
            for survey in PLAN['markets']:
                prev = None
                for key in PLAN['modes']:
                    z = np.array(item[survey][key])
                    require(len(z)==6 and np.isfinite(z).all() and z[0]>=0 and z[-1]>=0 and
                            z[1]<=z[2] and z[3]<=z[4] and max(abs(z[1:5]))<z[0]+1.e-9,'Bounds')
                    dom = z*np.array([1,-1,1,-1,1,-1])
                    require(prev is None or min(dom-prev)>=-1.e-8,'Nested sets')
                    prev = dom
    return v


def targets():
    obs = read(dj.OUT)['market']
    return {k:dict(level=obs['inventory'][k],ratio=obs['stocks'][k]['ratio'],
                   target=[obs['stocks'][k]['ratio']*obs['stocks'][k][w] for w in ('ps','qs')])
            for k in PLAN['markets']}


def run(root,out):
    private_directory(out)
    previous = mt.validate(read(mt.OUT))
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),observed=targets(),cases={})
    log = []
    for name in mn.PLAN['names']:
        path = root/'消息批次A'/name
        require(mt.digest(path/'audit.json')==previous['cases'][name]['files'][0],'Different impulse')
        _,cases = mw.load(path)
        m = mn.mr.Margins(mn.mr.design(name))
        data = v['cases'][name] = []
        tables = {}
        for j,a in enumerate(cases):
            mass,r,p,q = values(m,a)
            r /= np.linalg.norm(q)
            gram = r@r.T
            proj = r@np.column_stack([p/np.linalg.norm(p),q/np.linalg.norm(q)])
            if j==0:
                original = mass
                for key,u in v['observed'].items():
                    tables[key] = {k:clipped(mass,vertices(*args),u['level'])
                                   for k,args in PLAN['modes'].items()}
            else:
                require(np.array_equal(original,mass),'Anchor')
            entry = {}
            for key,u in v['observed'].items():
                entry[key] = {}
                for k,W in tables[key].items():
                    z = bounds(W,gram,proj,u['level'],np.asarray(u['target']))
                    entry[key][k] = z
                    log.append(dict(design=name,case=j,survey=key,scope=k,**dict(zip(PLAN['keys'],z))))
            data.append(entry)
        print(name,flush=True)
    return finish(out,validate(v),{'limits.csv':log})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    v = run(args.root,args.out)
    if args.publish:
        write_json(OUT,v)
