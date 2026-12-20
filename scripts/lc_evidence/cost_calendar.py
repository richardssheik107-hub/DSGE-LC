"""Cost announcements and demand announcements on separate calendars.

All previous line decisions and scale changes are paired. Cost weights affect the
exogenous marginal input state and the RE policy, not recorded procurement prices.
"""
import argparse
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import root

from . import scheduled_commitment as sc
from .record import (read,require,check_hashes,fingerprints,digest,write_json,
                     private_directory,close)

sr,lead = sc.sr,sc.lead
FILES = [*sc.FILES,Path(__file__).resolve()]
PLAN = dict(planning=[0.,*sc.PLAN['strengths']],cost=['energy','sum'],
            seed=sc.PLAN['seed'],months=69,draws=512,
            note='Pooled arrival over three months per lead_test cost3 and both3. '
                 'Fixed L2 and L1 scaling, same 4 signs. Full 288 designs per planning strength. '
                 'One-month cost response retained as a precomputed benchmark, not resimulated.')


def designs():
    for norm,cost,case in product(PLAN['cost'],PLAN['planning'],sr.designs()):
        yield dict(**case,organize=cost,material=norm)


def queue(m,case):
    require(case['schedule'] in ['current','three'],'Demand routing')
    a = case['schedule']=='three'
    kind = case['material']
    require(kind in ['instant',*PLAN['cost']],'Cost routing')
    key = (('orders3' if a else 'current') if kind=='instant' else ('both3' if a else 'cost3'))
    q = lead.queue(m,key)
    if kind=='sum':
        q['R'][1] /= np.sqrt(3.)
        q['B'][1,1] /= np.sqrt(3.)
        q['weights'][1] = q['weights'][1]/np.sqrt(3.)
    for i,w in enumerate(q['weights']):
        shape = np.ones(3) if (a and i==0 or kind!='instant' and i==1) else np.ones(1)
        shape /= shape.sum() if i==1 and kind=='sum' else np.linalg.norm(shape)
        require(shape.shape==w.shape and abs(w-shape).max()<1.e-14,'Known weights')
        u = np.eye(4)[i]
        hidden = q['B'][m.ns:]@u
        tau = np.array(m.p.shock_scales)/m.scale[:4]
        for j,b in enumerate(np.r_[shape,0.]):
            realized = q['B'][:4]@u if j==0 else q['R'][:4]@hidden
            require(abs(realized-b*tau*u).max()<1.e-14,'Announcement calendar')
            if j:
                hidden = q['S']@hidden
    return q


def solve(case):
    m = sc.Planned(case)
    q = queue(m,case)
    def at(h):
        sol = lead.solve_linear(m,h)
        aug = sc.augment(m,q,sol,case)
        r,var = lead.leading(m,aug)
        return r,var,sol,aug
    ans = root(lambda h:at(h)[0],[-.1,.05],tol=1e-9)
    residual,var,s,g = at(ans.x)
    eig = np.linalg.eigvals(g['A'])
    d = dict(optimizer=bool(ans.success),message=str(ans.message),hedge=float(max(abs(residual))),
             variance=var,radius=float(max(abs(eig))),neutral=int(sum(abs(eig-1)<2.e-7)),
             linear=g['gap'],qz=lead.schur(g),direct=g['check'],
             margin=float(m.p.beta*m.c0.next_bonds[3]-m.p.collateral_bar*m.c0.spot*abs(s['holdings'][2])))
    require(d['hedge']<1.e-7 and max(d['linear'],d['qz'])<1.e-8 and d['neutral']==3 and
            d['radius']<1.00002 and min(d['margin'],var)>0,'Local equilibrium')
    return m,q,s,g,d


def trial(case,tape):
    m,q,s,g,test = solve(case)
    support,obs = sc.news.observations(m,s,g,tape)
    dummy = np.vstack((obs[1:,1],np.zeros((1,4))))
    aux,lines = sr.rev.lines.line_moments(m,s,g,np.stack((obs[:,0],obs[:,1],dummy),axis=2))
    full = np.concatenate((obs,lines),axis=1)
    curve = sc.moments(m,case,obs)
    gap = abs(sc.raw(m,q,s,g,case,1.))
    derivative = abs(sc.raw(m,q,s,g,case,.001)-sc.raw(m,q,s,g,case,-.001)).max()/.002
    require(derivative<1e-8,'Tangent derivative')
    return dict(test=test,**curve,window=sr.projected_window(full),
                minimum=min([support['minimum'],*aux['floor']]),
                raw=dict(peak=float(gap.max()),failed=int(sum(gap.max(1)>1e-8)),
                         derivative=float(derivative))),full


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and [r['case'] for r in v['cases']]==list(designs()),'Complete sweep')
    for i,r in enumerate(v['cases']):
        require(i==r['id'],'Order')
        if 'error' in r:
            require(bool(r['error']),'Failure details')
            continue
        a = r['test']
        require(a['hedge']<1.e-7 and max(a['linear'],a['qz'],r['raw']['derivative'])<1.e-8
                and a['variance']>0 and a['neutral']==3 and a['radius']<1.00002 and
                a['margin']>0 and a['direct']<1.e-10 and abs(r['orthogonal'])<1e-10,'Solve')
        require(0<r['target']<=r['announced']<=1 and r['gap']<1e-10,'Planning')
        for k in ('now','lag'):
            p = r[k]
            close(p['total'],p['updated']+p['miss'])
            close(p['miss'],p['expected_miss']+p['surprise'])
    return v


def run(out,resume):
    sr.validate(read(sr.OUT))
    key = dict(sha256_lf=fingerprints(FILES),plan=PLAN)
    if resume:
        require(read(out/'start.json')==key and not (out/'audit.json').exists(),'Wrong settings')
    else:
        private_directory(out)
        write_json(out/'start.json',key)
    tape = np.random.default_rng(PLAN['seed']).integers(16,size=(PLAN['draws'],PLAN['months']))
    data = []
    start = monotonic()
    for i,case in enumerate(designs()):
        dest = out/f'pair{i:04}.json'
        f = dest.with_suffix('.npy')
        if not dest.exists():
            try:
                z,v = trial(case,tape)
                with f.open('xb') as stream:
                    np.save(stream,v,allow_pickle=False)
                row = dict(id=i,case=case,**z,pulse=digest(f))
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                row = dict(id=i,case=case,error=str(exc))
            write_json(dest,row)
        row = read(dest)
        require(row['case']==case and ('error' in row or row['pulse']==digest(f)),'Case')
        data.append(row)
        if i%72==71 or 'error' in row:
            print(i,row.get('error',row.get('lag_miss')),round(monotonic()-start,1),flush=True)
    v = validate(dict(**key,cases=data))
    write_json(out/'audit.json',v)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--resume',action='store_true')
    run(**vars(cli.parse_args()))
