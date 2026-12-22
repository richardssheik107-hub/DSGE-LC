"""Tangent moment feasibility. The shock mixture is relaxed only for an exclusion check."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import contract_pool as cp, delivery_timing as dt, summer_routes as sr
from .record import (VERIFY, check_hashes, close, fingerprints, finish, measurement, months, private_directory,
                     read, require, write_json)

rd = cp.rd
OUT = VERIFY/'lc_evidence_dispatch_moments_20261222.json'
FILES = list(dict.fromkeys([*cp.FILES,*dt.FILES,dt.OUT,*sr.FILES,sr.OUT,Path(__file__).resolve()]))
PLAN = dict(names=[*rd.CASES,'pool'],dates=['2023-02','2025-04'],paths=69,
            entries=['P variance','Q variance','PQ','lag P variance','lag P,Q','P,lag P'],
            quotes=['monthly average','last quote'],tolerance=2e-5,cut_limit=90,
            scope='Fixed local responses, independent over months. Relax only the instantaneous '
            'three-coordinate covariance. Omit one change after matching and then recenter.')


def loads(name):
    m = cp.Separate(cp.CASE) if name=='pool' else rd.Dispatch(rd.design(name))
    res = rd.sa.jets.op.b.op.re.select_portfolio(m)
    s = res['solution']
    values = np.linalg.eigvals(s['transition'])
    quality = dict(steady=m.stationary_check(s),linear=float(s['linear_equation_max_residual']),
                   hedge=float(res['portfolio_scaled_residual']),radius=float(abs(values).max()),
                   neutral=int(sum(abs(values-1)<2e-7)),slack=float(res['zero_risk_anchor_collateral_slack']))
    state = np.eye(m.ns,4)*(np.array(m.p.shock_scales)/m.scale[:4])
    history = []
    for _ in range(PLAN['paths']):
        history.append(s['policy'][[4,0]]@state)
        state = s['transition']@state
    impulse = np.array(history)
    require(np.max(abs(impulse[:,:,3]))<1.e-12,'Collateral in slack branch')
    j = np.arange(37,64)[:,None]-np.arange(len(history))

    def at(k):
        return np.where((k>=0)[:,:,None,None],impulse[k,:,:3],0.)

    monthly = at(j)-at(j-1)
    lagged = at(j-1)-at(j-2)
    return np.concatenate([monthly,lagged[:,:,:1]],axis=2),quality


def observed(base,e):
    dates,(p,q),_,_ = dt.chart.market(base,e)
    lag = dt.chart.band.scales.ray.w.la.inputs(base,e/'产能口径/正式核验')[-1]
    require(dates==months(*PLAN['dates']) and np.allclose(lag[1:],p[:-1]),'Joint timing')
    return np.column_stack([p,q,lag])


def last_quote(base,data):
    daily = measurement(base/'第一阶段_产业依据与方程检验/研究复核','daily_local.csv','计算结果')
    tab = {z['month']:z for z in sr.cost.panel(base)}
    levels = []
    for t in months('2022-12',PLAN['dates'][1]):
        prices = sorted((r['date'],float(r['P'])) for r in daily if r['date'][:7]==t and r['P'])
        levels.append(prices[-1][1]/float(tab[t]['cpi']))
    dp = np.diff(np.log(levels))
    ret = np.column_stack((dp[1:],data[:,1],dp[:-1]))
    prior = sr.validate(read(sr.OUT))['samples']['last_monthly_27']
    for k,j in [('now',0),('lag',2)]:
        close(np.corrcoef(ret[:,j],ret[:,1])[0,1],prior[k]['total'],1.e-10)
    return ret


def matrices(data,impulses):
    """Normalize by empirical sd. Variances then have targets one."""
    scale = data.std(axis=0,ddof=1)
    x = (data-data.mean(0))/scale
    h = (impulses-impulses.mean(0))/scale[:,None]
    targets,terms = [],[]
    for i,j in [(0,0),(1,1),(0,1),(2,2),(2,1),(0,2)]:
        targets.append(float(x[:,i]@x[:,j]/(len(x)-1)))
        a = h[:,:,i].reshape(-1,3).T@h[:,:,j].reshape(-1,3)/(len(x)-1)
        terms.append((a+a.T)*.5)
    return np.array(targets),np.array(terms),scale


def bracket(t,b,diagonal=False):
    """Positive mixtures of rank-one covariances. Return a primal and a dual bound."""
    require(len(t) in (3,5,6) and b.shape==(len(t),3,3),'Moment system')
    diag = [0,1] if len(t)==3 else [0,1,3]
    h = b[diag].sum(0)
    # Diagonal congruence preserves both the PSD and independent cones.
    w = np.sqrt(np.diag(h))
    require(np.isfinite(w).all() and min(w)>0,'Common null direction')
    a = b/np.outer(w,w)
    base = a[diag].sum(0)
    floor = np.linalg.eigvalsh(base)[0]
    require(floor>1e-9,'Common null direction')
    cols = list(np.eye(3))
    for it in range(PLAN['cut_limit']):
        v = np.array(cols)
        D = np.einsum('ai,kij,aj->ka',v,a,v)
        rows = np.column_stack([np.vstack([D,-D]),-np.ones(2*len(t))])
        sol = linprog(np.r_[np.zeros(len(v)),1.],A_ub=rows,b_ub=np.r_[t,-t],method='highs',
                      options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        require(sol.success,'Moment LP')
        prior = (v.T*np.maximum(0.,sol.x[:-1]))@v
        upper = float(max(abs(np.einsum('kij,ji->k',a,prior)-t)))
        left,right = np.split(sol.ineqlin.marginals,2)
        y = right-left
        cut = y@a.reshape(len(t),-1)
        cut = cut.reshape(3,3)
        lam,U = np.linalg.eigh(cut)
        smallest = min(cut.diagonal()) if diagonal else lam[0]
        y[diag] += (max(0.,-smallest)+1.e-12)/floor
        y /= max(1.,abs(y).sum())
        test = np.einsum('k,kij->ij',y,a)
        check = min(test.diagonal()) if diagonal else min(np.linalg.eigvalsh(test))
        require(check>=-1.e-11 and np.linalg.eigvalsh(prior).min()>=-1.e-9,'Moment cone')
        lower = max(0.,float(-t@y))
        require(lower<=upper+1e-8,'Weak duality')
        if upper-lower<=PLAN['tolerance']:
            return dict(lower=lower,upper=upper,steps=it+1,certificate=y.tolist(),
                        dual_min=float(check))
        require(not diagonal,'Diagonal precision')
        cols.extend(U[:,j] for j in range(3) if lam[j]<-1.e-12)
    raise ArithmeticError('Primal-dual bracket did not close')


def score(data,impulses):
    t,b,s = matrices(data,impulses)
    pp,qq,pq = [u.diagonal() for u in b[:3]]
    require(min(qq)>0,'Missing production responses')
    parts = pq/np.sqrt(sum(pp)*sum(qq))
    return dict(total=float(sum(parts)),parts=parts.tolist(),ratio=(np.sqrt(pp/qq)*s[0]/s[1]).tolist(),
                diag=bracket(t[:3],b[:3],True),price_quantity=bracket(t[:3],b[:3]),
                no_serial=bracket(t[:5],b[:5]),
                no_lag_q=bracket(np.delete(t,4),np.delete(b,4,axis=0)),
                timing=bracket(t,b))


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and list(v['cases'])==PLAN['names'],'Design')
    for a in v['cases'].values():
        z = a['quality']
        require(z['neutral']==3 and z['radius']<1.00002 and z['slack']>0 and
                max(z['steady'],z['linear'])<1.e-8 and z['hedge']<1.e-7,'Anchor')
        close(a['total'],sum(a['parts']))
        for label in ('diag','price_quantity','no_serial','no_lag_q','timing','last','last_no_serial'):
            k = a[label]
            require(0<=k['lower']<=k['upper']+1.e-8 and k['upper']-k['lower']<=PLAN['tolerance']
                    and sum(map(abs,k['certificate']))<=1+1e-10 and k['dual_min']>=-1e-11,'Bound')
        require(a['price_quantity']['lower']<=min(a['diag']['upper'],a['timing']['upper'])+1.e-8,
                'Relaxation')
        for key in ('no_lag_q','no_serial'):
            require(a['price_quantity']['lower']<=a[key]['upper']+1.e-8 and
                    a[key]['lower']<=a['timing']['upper']+1.e-8,'Subset')
        require(a['last_no_serial']['lower']<=a['last']['upper']+1.e-8,'End quote')
    return v


def run(base,e,out):
    private_directory(out)
    data = observed(base,e)
    end = last_quote(base,data)
    v = dict(plan=PLAN,cor=np.corrcoef(data.T).tolist(),last_cor=np.corrcoef(end.T).tolist(),sha256_lf=fingerprints(FILES),cases={},
             target_ratio=float(data[:,0].std()/data[:,1].std()))
    details = []
    for name in PLAN['names']:
        h,quality = loads(name)
        row = score(data,h)
        t_end,b_end,_ = matrices(end,h)
        row['last'] = bracket(t_end,b_end)
        row['last_no_serial'] = bracket(t_end[:5],b_end[:5])
        row['quality'] = quality
        keep = []
        for i in range(len(data)):
            mask = np.arange(len(data))!=i
            tt,bb,ss = matrices(data[mask],h[mask])
            bracket0 = bracket(tt,bb)
            ratio = np.sqrt(bb[0].diagonal()/bb[1].diagonal()).max()
            keep.append(dict(case=name,omit=i,lower=bracket0['lower'],upper=bracket0['upper'],
                             ratio=float(ratio)))
        details.extend(keep)
        row['leave_lower'] = min(z['lower'] for z in keep)
        row['leave_ratio'] = max(z['ratio'] for z in keep)
        v['cases'][name] = row
        print(name,row['total'],row['timing']['lower'],row['leave_lower'],flush=True)
    return finish(out,validate(v),{'leave.csv':details})


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    for key in ['base','e','out']:
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--publish',action='store_true')
    args = cli.parse_args()
    result = run(args.base,args.e,args.out)
    if args.publish:
        write_json(OUT,result)
