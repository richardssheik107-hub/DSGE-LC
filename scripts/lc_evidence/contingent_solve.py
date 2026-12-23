"""Solve the positive-risk 26-condition policy on a fixed event calendar.

A transitory operating state is revealed before decisions. Each point is
solved with the original conditional probabilities, not fixed positions.
Independent validation runs in a fresh process without calling the root finder.
"""
import argparse
from pathlib import Path

import numpy as np

from . import contingent as c
from .record import digest, fingerprints, private_directory, require, write_json

FILES = [*c.FILES,Path(__file__).resolve()]
GRID = {
    # Lost throughput of the running mica equipment, normal early window,
    # additional inherited free goods, financing offset. Last two in Q0 and P0 Q0.
    'base':[0.,0.,0.,0.],
    'regular':[0.,.20,0.,0.],
    'mica':[.15,0.,0.,0.],
    'both':[.15,.20,0.,0.],
    'near':[0.,.185,0.,0.],
    'joint20':[.20,.20,0.,0.],
    'hard25':[.25,0.,0.,0.],
    'extra_goods':[0.,0.,.20,0.],
    'financed':[0.,0.,.20,1.]}
PLAN = dict(roles=c.mc.ROLES,grid=GRID,limits=c.mc.PLAN['limits'],ordinary=list(range(16)),
            inherited=[0,1,14,15],compare=['base','regular','mica','both'],axes=['sc','mica','salt'],
            horizon=1,future=16,following=256,
            scope='Synthetic, one dated event with G6 continuation. First four treatments form a '
                  'paired exercise. All cases retrospective. No claim on persistent disturbances.')


def setup(m,name,i):
    rate,window,inv,funded = GRID[name]
    state = m.base.copy()
    state[:4] += m.eps[i]*m.p.shock_scales
    state[18] += m.c0.q*inv
    shift = funded*m.c0.spot*m.c0.q*inv
    state[12] -= shift
    state[13] += shift
    return state,np.array([0.,rate,0.]),window*m.c0.q


def signs(name):
    return PLAN['inherited' if GRID[name][2] else 'ordinary']


def run(root,role,out):
    private_directory(out)
    k = PLAN['roles'][role]
    m,f = c.load(root,k)
    approx = c.tangent_policy(m,f)
    results = {}
    record = dict(sha256_lf=fingerprints(FILES),plan=PLAN,key=k,role=role,search={})
    require(np.array_equal(m.eps[::2,:3],m.eps[1::2,:3]) and np.all(m.eps[::2,3]!=m.eps[1::2,3]),
            'Only the current slack collateral coordinate may differ')
    for name in GRID:
        info = []
        pts = []
        for j in signs(name)[::2]:
            x,loss,slot = setup(m,name,j)
            v,trace = c.solve(m,f,approx,x,loss,slot)
            require(v.shape==(26,) and np.isfinite(v).all(),'Finite iterate')
            info.append(trace)
            pts.append(v)
        record['search'][name] = info
        results[name] = np.array(pts)
        print(role,name,max(r['peak'] for r in info),sum(r['calls'] for r in info),flush=True)
    file = out/'policy.npz'
    with file.open('xb') as h:
        np.savez(h,**results)
    record['event_policy'] = digest(file)
    write_json(out/'solve.json',record)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--role',choices=PLAN['roles'],required=True)
    p.add_argument('--out',type=Path,required=True)
    cfg = p.parse_args()
    run(cfg.root,cfg.role,cfg.out)
