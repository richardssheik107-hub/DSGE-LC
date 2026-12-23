"""State continuation from the low stock regime. Do not overwrite failed cold starts."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import root

from . import contingent_read as old
from .record import (VERIFY, check_hashes, digest, fingerprints, finish, private_directory,
                     read, require, write_json)

c,ca,exp = old.c,old.ca,old.experiment
OUT = VERIFY/'lc_evidence_stock_ladder_20261223.json'
FILES = [*old.FILES,Path(__file__).resolve()]
PLAN = dict(additions=[0.,.005,.01,.02,.04,.06,.08,.10,.12,.14,.16,.18,.20,.24,.27],
            funding=[0.,1.],signs=[0,14],roles=exp.PLAN['roles'],limits=exp.PLAN['limits'],
            scope='Each step changes the inherited free stock, not its optimum today. '
                  'Hold all other states fixed, or offset the initial asset value with producer debt. '
                  'Same full G6 continuation at every evaluation. All roots are retained.')


def transform(v):
    u = v.copy()
    u[...,7:11] = np.expm1(v[...,7:11])
    return u


def invert(u):
    r = u.copy()
    r[...,7:11] = np.log1p(u[...,7:11])
    return r


def find(m,f,approx,x,start):
    """Use logs for all four consumptions. No change to original right-hand sides."""
    def equation(u,policy):
        xx = np.tile(x.astype(u.dtype),(len(u),1))
        z = c.recover(m,xx,*c.control(m,transform(u)),np.zeros(3),0.)
        _,w = c.forward(m,policy,xx,z)
        return c.equations(m,xx,z,w,True)
    def jac(v):
        step = 1.e-20
        return (equation(v+1j*step*np.eye(26),approx).imag/step).T
    def residual(v):
        return equation(v[None],f)[0]
    trial = root(residual,start,jac=jac,method='hybr',options=dict(xtol=2.e-11,factor=.15,maxfev=44))
    return trial.x,dict(code=int(trial.status),calls=trial.nfev,scaled=float(abs(trial.fun).max()))


def solve(root,role,src,out):
    private_directory(out)
    prior,points = old.read_frozen(src,role)
    m,f = c.load(root,PLAN['roles'][role])
    approx = c.tangent_policy(m,f)
    result = dict(plan=PLAN,role=role,source=prior['event_policy'],sha256_lf=fingerprints(FILES))
    samples = []
    for sign in PLAN['signs']:
        for financed in PLAN['funding']:
            anchor = exp.setup(m,'base',sign)[0]
            branch = []
            for amount in PLAN['additions']:
                x = anchor.copy()
                x[18] += amount*m.c0.q
                cash = amount*m.c0.q*m.c0.spot*financed
                x[12] -= cash
                x[13] += cash
                if amount==0:
                    u = invert(points['base'][sign//2])
                    trace = dict(code=0,calls=0,scaled=prior['search']['base'][sign//2]['peak'])
                else:
                    v,prev = branch[-1]
                    start = v.copy()
                    if len(branch)>1:
                        v0,before = branch[-2]
                        start += (v-v0)*((amount-prev)/(prev-before))
                    u,trace = find(m,f,approx,x[None],start)
                require(np.isfinite(u).all(),'Last iterate')
                if trace['scaled']<1.e-8:
                    branch.append((u,amount))
                samples.append(dict(sign=sign,financed=financed,amount=amount,state=x.tolist(),
                                    controls=transform(u).tolist(),**trace))
                print(role,sign,financed,amount,trace['scaled'],trace['calls'],flush=True)
    result['samples'] = samples
    write_json(out/'frozen.json',result)


def check(root,role,src,out):
    private_directory(out)
    parent = read(src/'frozen.json')
    check_hashes(parent,FILES)
    require(parent['plan']==PLAN and parent['role']==role,'Continuation input')
    m,f = c.load(root,PLAN['roles'][role])
    before = exp.setup
    grid,raw = [],[]
    for row in parent['samples']:
        index,amount,funded = row['sign'],row['amount'],row['financed']
        x = np.array(row['state'])[None]
        d = x[0]-before(m,'base',index)[0]
        shift = d[18]*m.c0.spot*funded
        require(abs(d[18]-amount*m.c0.q)<1.e-14 and abs(d[12]+shift)+abs(d[13]-shift)<1.e-14 and
                np.count_nonzero(np.delete(d,[18,12,13]))==0,'Only opening balance')
        v = np.array(row['controls'])[None]
        z = c.recover(m,x,*c.control(m,v),np.zeros(3),0.)
        y,child = c.forward(m,f,x,z)
        first = old.audited(m,x,z,y,child)[0]
        last = m.successors(y[0],child)
        group = ((np.arange(16)//2)[:,None]*8+np.arange(16)[None,:]//2).ravel()
        end = old.repeat_controls(m,f,last,group)
        children = old.audited(m,y[0],child,last,end)
        worst = max(children,key=lambda t:t['peak'])
        path = [first,*children]
        summary = dict(sign=index,financed=funded,amount=amount,
            current=first['peak'],following=worst['peak'],slack=min(r['floor'] for r in path),
            settlement=max(r['settlement'] for r in path),binding=worst['binding'],
            rush_gap=float(z['rush_gap'][0]),inventory=float(z['inv'][0]/z['q'][0]),
            price=float(z['spot'][0]),opening=float(x[0,18]/m.c0.q),
            consumption=float(min(z['consumption'].min(),child['consumption'].min(),end['consumption'].min())))
        summary['valid'] = old.accepted(summary)
        grid.append(summary)
        raw.append(dict(key=[index,funded,amount],current=first,branches=children,after=y.tolist()))
        print(role,index,funded,amount,summary['current'],summary['following'],summary['valid'],flush=True)
    write_json(out/'nodes.json',raw)
    result = dict(plan=PLAN,sha256_lf=fingerprints(FILES),role=role,frozen=digest(src/'frozen.json'),
                  nodes=digest(out/'nodes.json'),results=grid)
    return finish(out,result,{'check.csv':grid})


def validate(record):
    check_hashes(record,FILES)
    require(record['plan']==PLAN and list(record['roles'])==list(PLAN['roles']),'Plan')
    for role,d in record['roles'].items():
        check_hashes(d,FILES)
        require(d['plan']==PLAN and d['role']==role,'Frozen choice')
        rows = d['results']
        require([(r['sign'],r['financed'],r['amount']) for r in rows]==[
            (i,f,a) for i in PLAN['signs'] for f in PLAN['funding'] for a in PLAN['additions']],'Rows')
        require(all(old.accepted(r)==r['valid'] for r in rows),'Criteria')
    return record


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root',type=Path)
    cli.add_argument('--src',type=Path)
    cli.add_argument('--role',choices=PLAN['roles'])
    cli.add_argument('--stage',choices=['solve','check','publish'],required=True)
    cli.add_argument('--out',type=Path,required=True)
    args = cli.parse_args()
    if args.stage=='publish':
        roles = {role:read(args.out/role/'audit.json') for role in PLAN['roles']}
        write_json(OUT,validate(dict(plan=PLAN,sha256_lf=fingerprints(FILES),roles=roles)))
    else:
        step = solve if args.stage=='solve' else check
        step(args.root,args.role,args.src,args.out/args.role)
