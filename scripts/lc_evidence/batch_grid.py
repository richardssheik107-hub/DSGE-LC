"""Solve every predeclared order split, customer lane, routing cost and information regime."""
import argparse
from pathlib import Path

import numpy as np

from . import batch as b, batch_audit as au, operations_grid as og, operations_share as os
from .record import (VERIFY, read, require, finish, write_json, private_directory, close,
                     fingerprints, check_hashes)

PLAN = b.PLAN
FILES = list(dict.fromkeys([*au.FILES,*os.FILES,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_batch_grid_20261220.json'


def moment(ir, lo, hi, sd):
    x,y = og.lag.g.loads(ir,lo,hi)
    g = og.lag.forms(x[:,:,:3]/sd[0],y[:,:,:3]/sd[1])
    z = np.trace(g,axis1=1,axis2=2)
    s = np.sqrt(z[:2])
    norm = np.array([z[0],z[1],s.prod(),z[0],z[1],s.prod(),s.prod()])
    return dict(sd=(sd*s).tolist(), shape=(z/norm).tolist(),
                contribution=(g[2].diagonal()/norm[2]).tolist()), g


def distribution(x):
    return dict(n=len(x),positive=int(np.sum(x>0)),
                quantile=np.quantile(x,[.05,.5,.95]).tolist())


def simulate(m,h,coef,tape):
    # Columns 1,5 are log Q, log order to first order, column 6 is I/Qref.
    s = h['solution']
    x = np.zeros((len(tape),m.ns))
    V = m.c0.flexible+m.c0.commitment
    z,minima = [], []
    for col in tape.T:
        x = x@s['transition'].T
        x[:,:4] += m.eps[col]*np.array(m.p.shock_scales)/m.scale[:4]
        r = x@coef.T
        due = m.center[19]+m.scale[19]*x[:,19]
        inc = m.center[18]+m.scale[18]*x[:,18]
        T = m.tau*due
        v = V*(1+r[:,4])
        stock = m.c0.inventory+r[:,6]*m.qref
        q = m.c0.q*(1+r[:,1])
        minima.append([np.min(j) for j in [stock,q-T,due,v*(1-m.share)-T,
                                          m.share*v-m.p.inventory_survival*inc]])
        z.append(np.column_stack([r[:,:2],(q-T)/(m.c0.q-m.tau*m.c0.commitment)-1]))
    p,q,o = np.diff(np.stack(z)[34:],axis=0).T
    def cor(a,y):
        u,v = a-a.mean(1,keepdims=True),y-y.mean(1,keepdims=True)
        return (u*v).sum(1)/np.linalg.norm(u,axis=1)/np.linalg.norm(v,axis=1)
    return dict(full=distribution(cor(p,q)),own=distribution(cor(p,o)),
                floors=np.min(minima,axis=0).tolist())


def compute(case,bench,tape):
    m,h,checks = b.solve(case)
    fd = au.prior.differences(m,h)
    ir,coef = og.loadings(m,h)
    if case['second']==0 and not case['routing']:
        prior = dict(notice=case['notice'],**PLAN['fixed'])
        pm,ph,_ = og.op.solve(prior)
        ref,_ = og.loadings(pm,ph)
        checks['nested'] = float(np.max(abs(ir-ref)))
        checks['nested_positions'] = float(max(abs(h['solution']['holdings']-ph['solution']['holdings'])))
    sim = simulate(m,h,coef,tape)
    x = np.tile(m.moving_center(h['coefficients']),(16,1))
    x[:,:4] += m.eps*np.array(m.p.shock_scales)
    raw = list(au.audit(m,x,lambda x:m.controls(h['coefficients'],x)))
    scores,grams = [],[]
    for (lo,hi),ref in zip(PLAN['windows'],bench,strict=True):
        score,g = moment(ir,lo,hi,ref['sd'])
        scores.append(score)
        grams.append(g)
    dual = og.moments(ir,*bench[1]['sd'],np.array(bench[1]['shape']))
    A = np.array([os.block(t['shape']) for t in bench])
    G = np.array([os.cone(g) for g in grams])
    bound = os.bounds(A,G)
    os.evaluate_proof(A,G,bound)
    return dict(design=case,check=checks,fd=fd,local=scores,simulation=sim,
                raw_failed=sum(t['peak']>PLAN['raw'] or t['floor']<=0 for t in raw),
                linear_impact_peak=max(t['peak'] for t in raw),floor=min(t['floor'] for t in raw),
                two_windows=bound,components=G.tolist(),late_gap=dual['free']),ir,raw


def validate(v):
    check_hashes(v,FILES)
    bench = read(os.WINDOW)['summary']['empirical']
    require(v['benchmark']==bench and v['plan']==PLAN,'Benchmark / scope')
    ref = list(b.designs())
    all_cases = v['cases']+v['failures']
    require(sorted(t['id'] for t in all_cases)==list(range(len(ref))) and len(ref)==42,'Case loss')
    for t in all_cases:
        require(t['design']==ref[t['id']],'Design order')
    for t in v['cases']:
        c = t['check']
        require(c['linear']<PLAN['linear'] and c['hedge']<PLAN['portfolio'] and c['neutral']==3
                and c['radius']<1.00002 and c['anchor']<1e-10 and c['margin']>0
                and max(t['fd'][2:])<2e-7 and t['fd'][0]>t['fd'][1], 'Linear and derivative checks')
        if not t['design']['second'] and not t['design']['routing']:
            require(c['nested']<1e-10 and c['nested_positions']<1e-8, 'Nesting violation')
        A = np.array([os.block(k['shape']) for k in bench])
        G = np.array(t['components'])
        os.evaluate_proof(A,G,t['two_windows'])
        for j,mom in enumerate(t['local']):
            r = G[j].sum(axis=0)
            close(r[0,1]/np.sqrt(r[0,0]*r[1,1]),mom['shape'][2])
            close(sum(mom['contribution']),mom['shape'][2])
            for k in (0,1):
                close(mom['sd'][k],bench[j]['sd'][k]*np.sqrt(r[k,k]))
            for k,l,h in [(3,0,2),(4,1,3),(5,0,3),(6,1,2)]:
                close(r[l,h]/np.sqrt(r[l,l]*r[h,h]),mom['shape'][k])
        require(t['simulation']['full']['n']==PLAN['grid_paths'] and 0<=t['raw_failed']<=16
                and t['late_gap'][1]-t['late_gap'][0]<4e-6,'Finite path accounting')
    return v


def run(out):
    saved = private_directory(out)
    hashes = fingerprints(FILES)
    bench = read(os.WINDOW)['summary']['empirical']
    tape = np.random.default_rng(PLAN['grid_seed']).integers(16,size=(PLAN['grid_paths'],PLAN['months']))
    cases,failures,responses,logs = [],[],[],[]
    for i,case in enumerate(b.designs()):
        try:
            t,ir,raw = compute(case,bench,tape)
        except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as e:
            failures.append(dict(id=i,design=case,error=str(e)[:300]))
            print('failed',i,str(e)[:160],flush=True)
            continue
        cases.append(dict(id=i,**t))
        logs.extend(dict(case=i,sign=k,**q) for k,q in enumerate(raw))
        keys = ('spot','q','forward','planned','delivered','order','stock')
        responses.extend(dict(case=i,month=j,shock=k,**dict(zip(keys,u,strict=True)))
                         for j,row in enumerate(ir) for k,u in enumerate(row))
        print(i, *(round(t['local'][1]['shape'][k],4) for k in (2,5,6)),t['raw_failed'],flush=True)
    rec = validate(dict(sha256_lf=hashes,benchmark=bench,plan=PLAN,cases=cases,failures=failures))
    return finish(saved,rec,{'impulse.csv':responses,'impact.csv':logs})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    require(not opt.publish or opt.out,'Recompute before publishing')
    result = run(opt.out) if opt.out else validate(read(OUT))
    if opt.publish:
        write_json(OUT,result)
    print(len(result['cases']),len(result['failures']))
