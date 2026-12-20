"""Public joint signals with delayed incidence in either activity or input costs.

The original four signs still arrive independently. In the experimental
calendars one of them has a known second use. Fix the variance of each
marginal flow, allow its cross-lag covariance to change. Keep the original
equations and calibrated files untouched. Solve each policy separately.
"""
import argparse
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import root

from . import cost_calendar as cc
from .record import (check_hashes,close,digest,fingerprints,private_directory,
                     read,require,write_json)

sc,lead = cc.sc,cc.lead
FILES = [*cc.FILES,Path(__file__).resolve()]
PLAN = dict(sources=[0,1],delays=[0,1,3],weight=float(1/np.sqrt(2)),strength=0.,
            monthly=69,seed=202612206601,draws=512,baseline=144,limit=1.e-8,
            note='Paired diagnostic on all 144 contemporaneous-demand start cases with '
                 'no preparation charge. First innovation(s) visible at revision are indexed '
                 'by original signs, not by the new combinations. No ex post substitution. '
                 'Synchronous and 1/3-month delayed common input. Equal L2 weights. '
                 'Positive shared incidence is a hypothesis, not a contract coefficient.')


def designs():
    for s,t in product(PLAN['sources'],PLAN['delays']):
        for i,a in enumerate(cc.sr.designs()):
            if a['schedule']=='current':
                yield dict(a,organize=PLAN['strength'],source=s,wait=t,reference=i)


def schedule(m,s,t,weight):
    require(s in (0,1) and isinstance(t,int) and t>=0 and 0<=weight<1.,'Timing')
    j = 1-s
    gain = np.array(m.p.shock_scales)/m.scale[:4]
    R = np.zeros((m.ns,t))
    S = np.eye(t,k=-1)
    B = np.zeros((m.ns+t,4))
    B[:4] = np.diag(gain)
    B[j,j] *= np.sqrt(1-weight**2)
    if t:
        B[m.ns,s] = 1.
        R[j,t-1] = weight*gain[j]
    else:
        B[j,s] = weight*gain[j]
    flow = np.zeros((t+1,4,4))
    flow[0] = np.eye(4)
    flow[0,j,j] = np.sqrt(1-weight**2)
    flow[t,j,s] = weight
    tail = B[m.ns:]
    for h in range(t+2):
        step = B[:4] if h==0 else R[:4]@tail
        exp = flow[h] if h<=t else np.zeros((4,4))
        require(np.max(abs(step/gain[:,None]-exp))<1.e-13,'Arrival')
        if h:
            tail = S@tail
    for d in range(t+1):
        v = np.einsum('tij,tkj->ik',flow[d:],flow[:t+1-d])
        target = np.eye(4) if d==0 else np.zeros((4,4))
        if d==t:
            target[j,s] = weight
            if not d:
                target[s,j] = weight
        require(abs(v-target).max()<1.e-12,'Moment of marginal arrivals')
    # lead.augment uses maximum queue length only. Nothing consumes a diagonal filter here.
    return dict(B=B,R=R,S=S,weights=list(flow.transpose(1,0,2)),flow=flow)


def solve(case,weight):
    m = sc.Planned(case)
    queue = schedule(m,case['source'],case['wait'],weight)
    def at(h):
        s = lead.solve_linear(m,h)
        g = sc.augment(m,queue,s,case)
        diff,var = lead.leading(m,g)
        return diff,var,s,g
    sol = root(lambda h:at(h)[0],[-.1,.05],tol=1.e-9)
    r,var,s,g = at(sol.x)
    eig = np.linalg.eigvals(g['A'])
    test = dict(optimizer=bool(sol.success),message=str(sol.message),hedge=float(max(abs(r))),
                variance=float(var),radius=float(max(abs(eig))),neutral=int(sum(abs(eig-1)<2.e-7)),
                linear=g['gap'],qz=lead.schur(g),direct=g['check'],
                margin=float(m.p.beta*m.c0.next_bonds[3]-m.p.collateral_bar*m.c0.spot*abs(s['holdings'][2])))
    require(test['hedge']<1.e-7 and max(test['linear'],test['qz'],test['direct'])<PLAN['limit']
            and test['radius']<1.00002 and test['neutral']==3 and min(var,test['margin'])>0,
            'Equilibrium')
    return m,queue,s,g,test


def trial(case,tape,weight):
    m,q,s,g,test = solve(case,weight)
    support,obs = sc.news.observations(m,s,g,tape)
    future = np.vstack((obs[1:,1],np.zeros((1,4))))
    aux,lines = cc.sr.rev.lines.line_moments(m,s,g,np.stack((obs[:,0],obs[:,1],future),axis=2))
    full = np.concatenate((obs,lines),axis=1)
    require(full.shape==(69,21,4) and np.isfinite(full).all(),'Loadings')
    # Existing original-equation diagnostic. Retain failures at full shock scale.
    raw = abs(sc.raw(m,q,s,g,case,1.))
    d = abs(sc.raw(m,q,s,g,case,.001)-sc.raw(m,q,s,g,case,-.001)).max()/.002
    require(d<PLAN['limit'] and np.isfinite(raw).all(),'Local derivative')
    info = dict(test=test,minimum=min([support['minimum'],*aux['floor']]),
                raw=dict(peak=float(raw.max()),failed=int(sum(raw.max(1)>PLAN['limit'])),derivative=float(d)),
                flow=q['flow'].tolist())
    return info,full


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and [a['case'] for a in v['cases']]==list(designs())
            and len(v['cases'])==864,'Grid')
    for i,row in enumerate(v['cases']):
        require(row['id']==i,'ID')
        if 'error' in row:
            require(bool(row['error']),'Failure message')
            continue
        a = row['test']
        require(a['hedge']<1.e-7 and max(a['linear'],a['qz'],a['direct'],row['raw']['derivative'])
                <PLAN['limit'] and a['radius']<1.00002 and a['neutral']==3 and
                min(a['variance'],a['margin'])>0 and 0<=row['raw']['failed']<=16,'Diagnostics')
    return v


def run(out,resume):
    cc.sr.validate(read(cc.sr.OUT))
    header = dict(plan=PLAN,sha256_lf=fingerprints(FILES))
    if resume:
        require(read(out/'start.json')==header and not (out/'audit.json').exists(),'Settings')
    else:
        private_directory(out)
        write_json(out/'start.json',header)
    tape = np.random.default_rng(PLAN['seed']).integers(16,size=(PLAN['draws'],PLAN['monthly']))
    start = monotonic()
    records = []
    for i,case in enumerate(designs()):
        meta = out/f'joint{i:03}.json'
        file = meta.with_suffix('.npy')
        if not meta.exists():
            try:
                info,pulse = trial(case,tape,PLAN['weight'])
                with file.open('xb') as h:
                    np.save(h,pulse,allow_pickle=False)
                r = dict(id=i,case=case,**info,sha256=digest(file))
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                r = dict(id=i,case=case,error=str(exc))
            write_json(meta,r)
        r = read(meta)
        require(r['case']==case and ('error' in r or digest(file)==r['sha256']),'Block')
        records.append(r)
        if i%48==47 or 'error' in r:
            print(i,round(monotonic()-start,1),r.get('error',''),flush=True)
    write_json(out/'audit.json',validate(dict(**header,cases=records)))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--resume',action='store_true')
    run(**vars(cli.parse_args()))
