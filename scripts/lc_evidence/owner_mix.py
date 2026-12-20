"""How much monthly output would have to be differently controlled? Partial identification only."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import operations_risk as risk, delivery_gap as dg
from .record import (HERE,VERIFY,check_hashes,close,finish,fingerprints,months,
                     private_directory,read,require,rows,write_json)

SPEC = HERE/'owner_mix_scope.json'
PLAN = read(SPEC)
OUT = VERIFY/'lc_evidence_owner_mix_20261220.json'
FILES = list(dict.fromkeys([SPEC,Path(__file__).resolve(),*risk.FILES,risk.OUT,*dg.FILES,dg.OUT]))


def public_inputs(base):
    lab = base/'生产决策_20261220'
    clock = rows(lab/'产量预期/核算/clock.csv',read(dg.survey.OUT)['local_sha256']['clock.csv'])
    data = dg.cr.pq.setup.po.sp.sc.panel(base)
    dates = [t['month'] for t in clock]
    require(dates==[t['month'] for t in data]==months('2022-11',PLAN['cut']),'No unobserved month')
    p = np.array([float(t['real']) for t in clock[1:]])
    def field(k):
        return np.array([float(t[k]) if t[k] else np.nan for t in data])
    q = field('book_t')
    close(abs(np.diff(np.log(q))-[float(t['book']) for t in clock[1:]]).max(),0,1e-10)
    require(np.isfinite(p).all() and min(q)>0,'Market history')
    raw = field('recycle_t')
    ore = field('sc_t')+field('mica_t')+raw
    require(np.all((raw[2:]>0)&(raw[2:]<ore[2:])&(ore[2:]<q[2:])),'Route coverage')
    return dates,p,q,field('first_t'),raw,ore


def simulation(base):
    s = risk.validate(read(risk.OUT))
    require(s['paths']['R7']['failed']==0,'R7 gate')
    folder = base/'机制复核_20261220/高阶独立路径'
    data = rows(folder/'dynamic.csv',s['local_sha256']['dynamic.csv'])
    ans = np.full((8,69,2),np.nan)
    for t in data:
        if t['form']=='R7':
            i,j = int(t['path']),int(t['time'])
            require(np.isnan(ans[i,j]).all() and float(t['peak'])<=1e-8,'Path order')
            ans[i,j] = float(t['spot']),float(t['q'])
    require(np.min(ans)>0,'Missing path')
    return np.log(ans)


def basis(p):
    """Multiply by log quantity levels. Rows are same, P leads Q and Q leads P."""
    x = p-p.mean()
    n = len(p)
    y = np.vstack((x,np.r_[0,x[:-1]],np.r_[x[1:],0]))
    return (y-y.mean(axis=1,keepdims=True))@np.diff(np.eye(n+1),axis=0)/(x@x)


def targets(model,n):
    p,q = np.diff(model[:,-n:,0],axis=1),model[:,-n:,1]
    w = np.sum((p-p.mean(axis=1,keepdims=True))**2,axis=1)
    b = np.average(np.array([basis(x)@y for x,y in zip(p,q,strict=True)]),axis=0,weights=w)
    dy = np.diff(q,axis=1)
    return b,float(np.sqrt(np.mean(np.var(dy,axis=1,ddof=1))))


def sign_threshold(p,logq,mask=None,season=None):
    """Sharp minimum max omitted share for a nonpositive centered covariance."""
    n = len(p)
    m = np.ones(n,dtype=bool) if mask is None else mask
    d = np.ones((m.sum(),1)) if season is None else np.eye(12)[season[m]]
    r = p[m]-d@np.linalg.lstsq(d,p[m],rcond=None)[0]
    a = r@np.diff(np.eye(n+1),axis=0)[m]
    v = a@logq
    bound = max(0.,v)/np.maximum(a,0).sum()
    close(a@(logq-bound*(a>0)),min(0.,v),1e-10)
    return float(-np.expm1(-bound))


def program(B,logq,goal,cap):
    """Exact moment equality if attainable. Otherwise return positive L-infinity distance."""
    n = len(logq)
    b = B@logq-goal
    limits = [(0.,None if cap is None else float(t)) for t in (np.zeros(n) if cap is None else cap)]+[(0.,None)]
    obj = np.r_[np.zeros(n),1.]
    A = np.column_stack((np.eye(n),-np.ones(n)))
    E = np.column_stack((B,np.zeros(len(b))))
    opts = dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9)
    result = linprog(obj,A_ub=A,b_ub=np.zeros(n),A_eq=E,b_eq=b,bounds=limits,method='highs',options=opts)
    feasible = result.success
    if not feasible:
        require(cap is not None and result.status==2,'LP status')
        T = np.column_stack((np.vstack((B,-B)),-np.ones(2*len(b))))
        result = linprog(obj,A_ub=T,b_ub=np.r_[b,-b],bounds=limits,method='highs',options=opts)
        require(result.success,'Distance solver')
    u = result.x[:-1]
    gap = float(max(abs(B@(logq-u)-goal)))
    require(u.min()>=-1e-9 and (cap is None or max(u-cap)<1e-9),'Share limits')
    if feasible:
        lam = result.eqlin.marginals
        require(gap<1e-7,'Equation')
        close(result.fun,max(u))
        # Dual including caps: maximize lam*b - cap*gamma, where
        # ||positive(B.T@lam-gamma)||_1 <= 1 and gamma>=0.
        gamma = -result.upper.marginals[:-1]
        require(min(gamma)>=-1e-10 and np.maximum(B.T@lam-gamma,0).sum()<1+1e-8,'Peak dual')
        if cap is None:
            require(abs(gamma).max()<1e-12,'Uncapped dual')
        dual = lam@b-(0. if cap is None else gamma@cap)
    else:
        # Max over L1 directions of b*v - max_{0<=u<=cap} v*B*u.
        k = len(b)
        lam = result.ineqlin.marginals[:k]-result.ineqlin.marginals[k:]
        require(abs(lam).sum()<1+1e-9 and gap>1e-7,'Separating direction')
        dual = lam@b-np.maximum(lam@B,0)@cap
        close(gap,result.fun)
    close(dual,result.fun,1e-7)
    fraction = float(-np.expm1(-max(u))) if feasible else None
    return dict(feasible=bool(feasible),peak=fraction,distance=gap,duality=float(abs(dual-result.fun))),u


def triangle(logq,sigma,cap):
    """Triple-date Cauchy lower bound after arbitrary constant trend in log output."""
    n = len(logq)
    i,j,k = np.array(list(combinations(range(n),3))).T
    t = (j-i)/(k-i)
    dev = logq[j]-(1-t)*logq[i]-t*logq[k]
    scale = np.sqrt((n-2)*(j-i)*(k-j)/(k-i))
    v = abs(dev)-sigma*scale
    index = int(v.argmax())
    out = dict(lower=float(-np.expm1(-max(0.,v[index]))),
               witness=[int(x[index]) for x in (i,j,k)])
    if cap is not None:
        room = np.where(dev>0,cap[j],(1-t)*cap[i]+t*cap[k])
        out['sd_floor'] = float(max(0.,np.max((abs(dev)-room)/scale)))
    return out


def study(dates,p,q,initial,raw,ore,model,n,detail):
    y,x,keys = np.log(q[-n:]),p[1-n:],dates[-n:]
    B = basis(x)
    goal,sigma = targets(model,n)
    vals = [sign_threshold(x,y,np.arange(n-1)!=j) for j in range(n-1)]
    a = initial[-n:]
    z = dict(n=n-1,start=keys[0],beta=(B@y).tolist(),target=goal.tolist(),observed_sd=float(np.diff(y).std(ddof=1)),
             corr=float(np.corrcoef(x,np.diff(y))[0,1]),sigma=sigma,sign=sign_threshold(x,y),
             leave=[min(vals),max(vals)],first=sign_threshold(x,np.log(a)) if min(a)>0 and np.isfinite(a).all() else None,
             calendar=sign_threshold(x,y,season=np.array([int(t[-2:])-1 for t in keys[1:]])),tests=[])
    for kind,src in zip(PLAN['sources'],(None,raw,ore),strict=True):
        if src is not None and n>33:
            continue
        cap = None if src is None else -np.log1p(-src[-n:]/q[-n:])
        item = dict(route=kind,scale=triangle(y,sigma,cap))
        for name,g in zip(PLAN['targets'],(np.zeros(1),goal[:1],goal),strict=True):
            v,u = program(B[:len(g)],y,g,cap)
            if name==PLAN['targets'][0] and cap is None:
                close(v['peak'],z['sign'])
            item[name] = v
            for j,k in enumerate(keys):
                detail.append(dict(month=k,window=n-1,route=kind,target=name,feasible=v['feasible'],
                                   illustrative_share=-np.expm1(-u[j]),limit=-np.expm1(-cap[j]) if cap is not None else 1.,
                                   residual_output=np.exp(y[j]-u[j])))
        z['tests'].append(item)
    return z


def validate(v):
    check_hashes(v,FILES)
    require(v['plan']==PLAN and [t['n']+1 for t in v['studies']]==PLAN['levels'],'Window')
    close(v['studies'][0]['corr'],.41158663677222374)
    close(v['studies'][0]['sigma'],read(risk.OUT)['paths']['R7']['quantity_sd'])
    for t in v['studies']:
        require(t['n'] in [34,32,26] and t['sigma']>0 and t['leave'][0]<=t['leave'][1],'Panel')
        require([g['route'] for g in t['tests']]==PLAN['sources'][:1 if t['n']==34 else 3],'Coverage')
        for g in t['tests']:
            for k in PLAN['targets']:
                c = g[k]
                require(c['duality']<1e-7 and c['feasible']==(c['distance']<1e-7) and
                        (c['peak'] is None)==(not c['feasible']),'Certificates')
    return v


def run(base,out):
    sig = fingerprints(FILES)
    data = public_inputs(base)
    model = simulation(base)
    detail = []
    studies = [study(*data,model,n,detail) for n in PLAN['levels']]
    v = validate(dict(sha256_lf=sig,plan=PLAN,studies=studies))
    return finish(private_directory(out),v,{'allocations.csv':detail})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('base','out'):
        cli.add_argument('--'+key,type=Path)
    cli.add_argument('--publish',action='store_true')
    opt = cli.parse_args()
    if opt.base or opt.out:
        require(opt.base and opt.out,'Both paths')
        rec = run(opt.base,opt.out)
        if opt.publish:
            write_json(OUT,rec)
    else:
        require(not opt.publish,'Recompute first')
        rec = validate(read(OUT))
    for t in rec['studies']:
        print(t['n'],t['sign'],t['tests'][0]['R7_three']['peak'],t['tests'][0]['scale'])
