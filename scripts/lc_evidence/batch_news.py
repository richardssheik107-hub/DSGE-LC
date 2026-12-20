"""Follow a demand announcement from new orders to delivery and production.

Re-solve the portfolio for the exact arrival kernel of each experiment. Compare
the augmented Schur graph to the backward queue recursion, preserving full histories.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import root

from . import reserved_grid as grid, lead_test_solver as lead
from .record import (HERE, VERIFY, read, write_json, close, check_hashes, fingerprints,
                     require, private_directory, finish)

SPEC = HERE/'batch_news_scope.json'
PLAN = read(SPEC)
FILES = list(dict.fromkeys([*grid.FILES,grid.OUT,*lead.FILES,SPEC,Path(__file__).resolve()]))
OUT = VERIFY/'lc_evidence_batch_news_20261220.json'


def designs():
    for e,name,norm,scale in product(PLAN['advance'],PLAN['schedules'],PLAN['normalize'],PLAN['scales']):
        if name=='current' and norm=='energy':
            continue
        yield dict(advance=e,schedule=name,norm=norm,scale=scale)


def queue(m,case):
    w = np.array(PLAN['schedules'][case['schedule']],dtype=float)
    w *= case['scale']/(w.sum() if case['norm']=='sum' else np.linalg.norm(w))
    k = len(w)-1
    R = np.zeros((m.ns,k))
    S = np.eye(k,k=-1)
    B = np.zeros((m.ns+k,4))
    B[:4] = np.diag(np.array(m.p.shock_scales)/m.scale[:4])
    R[0] = B[0,0]*w[1:]
    B[0,0] *= w[0]
    if k:
        B[m.ns,0] = 1.
    return dict(R=R,S=S,B=B,weights=[w,*[np.ones(1) for _ in range(3)]])


def solve(case):
    m = grid.rv.Reserved(**dict(grid.SCOPE['chosen'],advance=case['advance']))
    require(m.interior,'Interior only')
    q = queue(m,case)
    def at(h):
        s = lead.solve_linear(m,h)
        g = lead.augment(s,q)
        a,var = lead.leading(m,g)
        return a,var,s,g
    result = root(lambda h:at(h)[0],[-.1,.05],tol=1e-9)
    residual,var,s,g = at(result.x)
    h = s['holdings']
    eig = np.linalg.eigvals(g['A'])
    score = dict(qz=lead.schur(g),linear=g['gap'],hedge=float(max(abs(residual))),
                 solver=bool(result.success),neutral=int(sum(abs(eig-1)<2e-7)),
                 radius=float(max(abs(eig))),variance=var,
                 margin=float(m.p.beta*m.c0.next_bonds[3]-m.p.collateral_bar*m.c0.spot*abs(h[2])))
    require(max(score['qz'],score['linear'])<1e-8 and score['hedge']<1e-7 and
            score['neutral']==3 and score['radius']<1.00002 and min(score['margin'],var)>0,'Gate')
    return m,q,s,g,score


def observations(m,s,g,tape):
    center = m.center.copy()
    center[m.hslice] = s['holdings'][:2]
    def given(v):
        x = center+m.scale*v[:m.ns]
        z = m.recover(x[None],(m.positive_anchor*np.exp(g['H']@v))[None],s['holdings'][None])
        return np.concatenate([np.log(z[k]) for k in ['spot','q','c','due','planned','toll','own','physical']]
               +[z['inv'],z['hurry'],(1-m.share)*(z['ds']+(1-m.e)*z['due'])-m.tau*(1-m.e)*z['due'],
                 z['q']-z['earmarked']-z['toll'],z['capacity']-z['q'],z['ds'],z['fee']-m.share*z['U']])
    anchor = given(np.zeros(g['n']))
    J = grid.rv.b.op.re.complex_jacobian(given,np.zeros(g['n']))
    u = g['B']
    span = np.zeros(len(anchor))
    levels,loads = [],[]
    states = np.zeros((len(tape),g['n']))
    for j in tape.T:
        loads.append(J@u)
        span += abs(loads[-1]).sum(axis=1)
        u = g['A']@u
        states = states@g['A'].T+m.eps[j]@g['B'].T
        levels.append(anchor+states@J.T)
    levels = np.stack(levels)
    floor = anchor[8:]-span[8:]
    p,q = np.diff(levels[34:,:,:2],axis=0).T
    p,q = p-p.mean(1,keepdims=True),q-q.mean(1,keepdims=True)
    den = np.linalg.norm(p,axis=1)*np.linalg.norm(q,axis=1)
    corr = (p*q).sum(axis=1)/den
    return dict(minimum=float(min(floor)),free_floor=float(floor[0]),
                crossed=int(np.sum(np.min(levels[:,:,8:],axis=(0,2))<=0)),
                positive=int(np.sum(corr>0)),median=float(np.median(corr))),np.array(loads)


def direct(m,q,s,g):
    # Exponential control map from the tangent, evaluated on the actual first
    # and second shock signs. This check does not promote a tangent to R7.
    center = m.center.copy()
    center[m.hslice] = s['holdings'][:2]
    def policy(v):
        x = center+m.scale*v[:,:m.ns]
        y = m.positive_anchor*np.exp(v@g['H'].T)
        z = m.recover(x,y,np.tile(s['holdings'],(len(x),1)))
        return x,z
    dx = m.eps@q['B'].T
    x,z = policy(dx)
    mean = np.einsum('k,bkj->bj',m.prob,m.successors(x,z))
    current_queue = dx[:,m.ns:]
    mean += (current_queue@q['R'].T)*m.scale
    next_dx = np.column_stack([(mean-center)/m.scale,current_queue@q['S'].T])
    y = (next_dx[:,None,:]+dx[None,:,:]).reshape(-1,g['n'])
    _,f = policy(y)
    f = {k:v.reshape(16,16,*v.shape[1:]) for k,v in f.items()}
    cond = m.conditions(x,z,f,False).reshape(16,-1)
    df = m.p.beta*(f['consumption']/z['consumption'][:,None,:])**-np.array(m.p.gamma)
    e = np.einsum('k,nks,nk->ns',m.prob,df,f['spot']-z['forward'][:,None])[:,1:]
    val = np.column_stack((cond[:,:10],e,cond[:,13:]))
    return dict(peak=float(abs(val).max()),failed=int(np.sum(np.max(abs(val),axis=1)>1e-8)))


def candidate(case,tape,bench):
    m,q,s,g,test = solve(case)
    ir,check,_ = lead.pulse(m,q,g)
    stats,obs = observations(m,s,g,tape)
    close(float(np.max(abs(obs[:,:2,:]-ir[:,:,:2].transpose(0,2,1)))),0,1e-10)
    local = [grid.bg.moment(ir,lo,hi,ref['sd'])[0] for (lo,hi),ref in
             zip(grid.bg.PLAN['windows'],bench,strict=True)]
    w = q['weights'][0]
    shape = local[1]['shape']
    return dict(design=case,test=test,support=stats,raw=direct(m,q,s,g),local=local,
                arrival=w.tolist(),announcement_sum=float(w.sum()),innovation_norm=float(np.linalg.norm(w)),
                qualitative=bool(min(shape[2:5])>0 and shape[5]>shape[6]>0),
                announcement_check=float(check)),obs


def validate(v):
    check_hashes(v,FILES)
    ref = grid.validate(read(grid.OUT))
    expected = list(designs())
    require(v['plan']==PLAN and v['benchmark']==ref['benchmark'],'Contract')
    allcases = v['cases']+v['failures']
    require(sorted(t['id'] for t in allcases)==list(range(len(expected))) and len(allcases)==54,'Case loss')
    for t in allcases:
        require(t['design']==expected[t['id']],'Case order')
    for t in v['cases']:
        d,test = t['design'],t['test']
        close(t['announcement_sum' if d['norm']=='sum' else 'innovation_norm'],d['scale'])
        require(test['qz']<1e-8 and test['hedge']<1e-7 and test['margin']>0 and
                test['linear']<1e-8 and test['neutral']==3 and t['announcement_check']<1e-10,'Checks')
        u = t['local'][1]['shape']
        require(t['qualitative']==(min(u[2:5])>0 and u[5]>u[6]>0),'Sign rule')
        require(t['support']['minimum']<=0 or t['support']['crossed']==0,'Support')
        if d['schedule']=='current' and d['scale']==1:
            k = dict(grid.SCOPE['chosen'],advance=d['advance'])
            other = next(c for c in ref['cases'] if c['design']==k)
            require(np.max(abs(np.array(u)-other['local'][1]['shape']))<1e-8,'Current benchmark')
    return v


def run(out):
    saved = private_directory(out)
    sig = fingerprints(FILES)
    bench = grid.validate(read(grid.OUT))['benchmark']
    tape = np.random.default_rng(PLAN['seed']).integers(16,size=(PLAN['paths'],PLAN['months']))
    cases,failures,loads = [],[],[]
    for i,case in enumerate(designs()):
        try:
            row,obs = candidate(case,tape,bench)
            cases.append(dict(id=i,**row))
            loads.append(dict(id=i,keys='P Q C L plan T own physical I urgency regular own_free capacity ds fee',
                              impulse=obs.tolist()))
            print(i,round(row['local'][1]['shape'][2],3),row['qualitative'],
                  round(row['support']['minimum'],6),row['support']['crossed'],flush=True)
        except (RuntimeError,ValueError,ArithmeticError,np.linalg.LinAlgError) as err:
            failures.append(dict(id=i,design=case,error=str(err)[:200]))
            print('failed',failures[-1],flush=True)
    rec = validate(dict(plan=PLAN,sha256_lf=sig,benchmark=bench,cases=cases,failures=failures))
    return finish(saved,rec,{'response.csv':loads})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    require(not args.publish or args.out,'Recompute before publishing')
    v = run(args.out) if args.out else validate(read(OUT))
    if args.publish:
        write_json(OUT,v)
    print(len(v['cases']),len(v['failures']))
