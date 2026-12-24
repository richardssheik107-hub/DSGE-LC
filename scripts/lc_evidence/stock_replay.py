"""Reopen one policy, evaluate every original equation and all 16 successors at each date."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import stock_project as proj
from .record import digest, fingerprints, finish, private_directory, require

a = proj.fp.a
fit, PLAN = proj.fit, proj.PLAN
FILES = [*proj.FILES, Path(__file__).resolve()]
FIELDS = ('spot forward q inv physical earmarked client c j planned a_sc a_mica a_salt '
          'bond_W bond_I bond_D position_I position_D arrivals_sc arrivals_mica '
          'use_sc use_mica adjust_deriv adjustment hurry delivered').split()


def tape():
    require(PLAN['validation_seed'] not in [proj.fp.PLAN['seed'],*proj.fp.PLAN['reserved']],
            'Separate validation tape')
    return np.random.default_rng(PLAN['validation_seed']).integers(16, size=(PLAN['paths'],PLAN['months']))


def passes(r):
    return bool(r['peak'] <= PLAN['limit'] and r['floor'] > 0
                and r['settlement'] <= PLAN['settlement'])


def evaluate(m, f, x):
    z = f(x)
    y = m.successors(x, z)
    flat = y.reshape(-1, m.ns)
    child = f(flat)
    # The original audit wrapper is restricted to factor 4. Its ledger and
    # original equations read the model's factor and apply to all three cases.
    raw = list(a.branches(m, x, z, y, child, a.detail(m,x,z), a.detail(m,flat,child)))
    return a.attach(m,z), y, raw


def simulate(base, root, out, s, degree):
    m, f, meta = proj.load(base, root, s, degree)
    private_directory(out)
    signs = tape()
    n, months = signs.shape
    x = np.tile(m.base, (n,1))
    x[:,:4] += m.eps[signs[:,0]]*m.p.shock_scales
    rows, tests = [], []
    for t in range(months):
        z, y, reports = evaluate(m, f, x)
        for i, raw in enumerate(reports):
            r = dict(t=t,path=i,sign=int(signs[i,t]),state=json.dumps(x[i].tolist(),allow_nan=False),
                     **{k:float(z[k][i]) for k in FIELDS})
            tests.append(dict(t=t,path=i,**raw.pop('raw')))
            rows.append(dict(**r,valid=passes(raw),**raw))
        if t+1 < months:
            x = y[np.arange(n),signs[:,t+1]]
        if (t+1)%12==0:
            print(s, degree, t+1, sum(not r['valid'] for r in rows),max(r['peak'] for r in rows),flush=True)
    link = a.link_error(m, rows, signs)
    src, folder = proj.paths(base, root, s, degree)
    require(len(rows)==n*months and digest(src)==meta['policy'] and
            digest(folder/'rule.npz')==meta['correction'], 'Frozen files')
    rec = dict(sha256_lf=fingerprints(FILES),plan=PLAN,factor=s,order=degree,
               policy=meta['policy'],projection=meta['correction'],sample=meta['sample'],
               max_link=link,kI=m.kI,spot=m.c0.spot,q=m.c0.q,
               failures=sum(not r['valid'] for r in rows),
               passed_paths=n-len({r['path'] for r in rows if not r['valid']}),
               max_error=max(r['peak'] for r in rows),min_margin=min(r['floor'] for r in rows),
               max_settlement=max(r['settlement'] for r in rows))
    finish(out, rec, {'rows.csv':rows,'equations.csv':tests})
    print({k:v for k,v in rec.items() if k not in ('sha256_lf','plan')},flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for name in ('base','root','out'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--degree',type=int,choices=PLAN['degrees'],required=True)
    cli.add_argument('--factor',type=int,choices=fit.FACTORS,required=True)
    args=cli.parse_args()
    with fit.design(args.factor):
        simulate(args.base,args.root,args.out,args.factor,args.degree)
