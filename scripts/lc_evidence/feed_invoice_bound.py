"""Exact sign support of the *linearized* one-month invoice comparison under native innovations."""
import argparse
from pathlib import Path

import numpy as np

from . import feed_response as fr, feed_advance_cost as cost
from .record import (VERIFY,check_hashes,close,fingerprints,finish,private_directory,read,
                     require,write_json)

OUT = VERIFY/'lc_evidence_feed_invoice_bound_20261223.json'
FILES = list(dict.fromkeys([*fr.FILES,*cost.FILES,Path(__file__).resolve()]))
PLAN = dict(keys=cost.fs.RULES,dates=[1,3,6,12,24,36,69,96,120],step=1.e-20,
            support='Only the four native independent signed innovations. Linearized invoice, '
                    'no feasibility assertion about the corresponding finite nonlinear histories.')


def check(a,v):
    """Direct directional derivative of the downstream bill, independent of the log-price algebra."""
    m = a.m
    n = len(v)-1
    h = 1j*PLAN['step']
    y = (h*v).reshape(-1,a.width)
    _,z = a.decode(y,np.zeros((len(y),2)))
    pre,point,cons = [u.reshape(n+1,4) for u in
                      [z['advance_price'],z['point_price'],z['consumption'][:,2]]]
    bill = pre[:-1]-m.loss*m.p.beta*(cons[1:]/cons[:-1])**(-m.p.gamma[2])*point[1:]
    return bill.imag/PLAN['step']


def table(q,ref,store):
    width = np.abs(q).sum(axis=0)
    s2 = (q*q).sum(axis=0)
    # Each date/sign is independent, so the worst tape is attained by flipping each nonzero coefficient.
    worst = np.where(q>0.,-1.,1.)
    close(ref+(q*worst).sum(),ref-width.sum(),1.e-12)
    return dict(lo=float(ref-width.sum()),hi=float(ref+width.sum()),spread=width.tolist(),
                parts=(s2/s2.sum()).tolist(),sd=float(np.sqrt(s2.sum())),
                excluding_charge=float(ref-width.sum()-store))


def one(key):
    a = fr.fa.Access(*fr.CASES[key])
    m,y = a.m,a.anchor
    adv,point = [float(y[k][0]) for k in ('advance_price','point_price')]
    ref = adv-m.loss*m.p.beta*point
    x = np.eye(m.ns,4)*(np.asarray(m.p.shock_scales)/m.scale[:4])
    paths = []
    for _ in range(max(PLAN['dates'])+1):
        paths.append(np.vstack([x,a.G@x]).T)
        x = a.T@x
    v = np.stack(paths)
    prices = [fr.fa.LABELS.index(k) for k in ('point_price','advance_price')]
    p,pre = (v@a.J['obs'][prices,:a.width].T).transpose(2,0,1)
    c = v[:,:,m.ns+10]
    q = adv*pre[:-1]-m.loss*m.p.beta*point*(p[1:]-m.p.gamma[2]*np.diff(c,axis=0))
    err = float(abs(q-check(a,v)).max())
    close(err,0.,1.e-11)
    return dict(ref=ref,price=float(m.c0.spot),storage=float(m.charge_store),derivative=err,
                terms=q.tolist(),support={str(n):table(q[:n],ref,m.charge_store) for n in PLAN['dates']})


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==list(PLAN['keys']),'Scope')
    for key,r in v['cases'].items():
        q = np.asarray(r['terms'])
        require(q.shape==(max(PLAN['dates']),4) and abs(q[:,3]).max()<1.e-12 and
                r['derivative']<1.e-11 and list(r['support'])==list(map(str,PLAN['dates'])),'Loads')
        for n in PLAN['dates']:
            t = table(q[:n],r['ref'],r['storage'])
            for k,x in t.items():
                close(abs(np.array(x)-r['support'][str(n)][k]).max(),0.,1.e-11)
    return v


def run(out):
    private_directory(out)
    v = dict(plan=PLAN,sha256_lf=fingerprints(FILES),cases={})
    items = []
    for key in PLAN['keys']:
        a = v['cases'][key] = one(key)
        for n,r in a['support'].items():
            items.append(dict(key=key,horizon=n,minimum=r['lo'],maximum=r['hi'],sd=r['sd']))
        print(key,a['derivative'],a['support']['120']['lo'],flush=True)
    return finish(out,validate(v),{'support.csv':items})


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--publish',action='store_true')
    q = p.parse_args()
    v = run(q.out)
    if q.publish:
        write_json(OUT,v)
