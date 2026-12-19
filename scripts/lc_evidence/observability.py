"""What can more complete or more accurate cost data buy? Synthetic design comparison."""
from pathlib import Path
import numpy as np
from . import solo_recovery as solo
from .record import HERE, read, require

fs = solo.fs
SPEC = HERE/'observability_scope.json'
PLAN = read(SPEC)
FILES = [*solo.FILES,SPEC,Path(__file__).resolve()]


def ar_load(rho,sigma,n,noise,diff):
    lags = np.arange(n)[:,None]-np.arange(n)
    ar = sigma*np.tril(rho**np.maximum(0,lags))
    a = np.c_[ar,noise*np.eye(n)]
    return np.diff(a,axis=0) if diff else a


def panel(raw,mode):
    y = fs.observed(raw)
    if mode=='original':
        return y
    price,quantity,basis,cost = raw
    if mode=='complete':
        lam,g,noise = fs.LINK
        m = lam*cost+g*price
    else:
        noise = {'direct':0.01,'precise':0.005}[mode]
        m = cost.copy()
    m[:,-fs.T:] += np.eye(fs.T)*noise
    return np.vstack([y[fs.view('PQB')],np.diff(m,axis=0)])


def estimate(target,load,draws):
    truth = solo.PLAN['baseline'][target]
    y = load(truth)@draws
    grid = np.array(fs.PLAN[target])
    loss = np.array([fs.criterion(load(v),y)[0] for v in grid])
    require(np.isfinite(loss).all(),'Nonfinite panel')
    return grid[loss.argmin(axis=0)]


def support(target,states):
    lag = np.vstack([np.zeros(states.shape[1]),states[:-1]])
    ok = []
    for v in fs.PLAN[target]:
        rho,s = solo.point(target,v)[:2]
        ok.append(np.max(abs(abs(states-rho*lag)-s),axis=0)<1e-12)
    ok = np.array(ok)
    require(np.all(ok.sum(0)==1),'Indistinguishable signs')
    return np.array(fs.PLAN[target])[ok.argmax(axis=0)]


def direct_draws():
    n = max(PLAN['lengths'])
    signs,errors = [],[]
    for seed in PLAN['seeds']:
        gen = np.random.default_rng(seed)
        signs.append(gen.choice([-1.,1.],(n,PLAN['reps'])))
        errors.append(gen.standard_normal((n,PLAN['reps'])))
    return np.hstack(signs),np.hstack(errors)


def run(ex,metrics):
    bank,_ = solo.kernels.load_bank(ex/'08_参数恢复/线性载荷')
    draws = np.hstack([fs.shock_draws(seed,solo.PLAN['replications_per_seed'])
                       for seed in solo.PLAN['seeds']])
    signs,errors = direct_draws()
    items,paths = [],[]

    def add(name,mode,n,noise,x,ref):
        source = solo.PLAN if name=='panel' else PLAN
        s = source['seeds']
        key = dict(target=target,experiment=name,mode=mode,months=n,noise=noise)
        score,_,near,edge = solo.score(target,x[:,None],solo.PLAN['baseline'][target])
        z = near.astype(float)-ref if ref is not None else np.zeros(len(x))
        require(len(x)==len(s)*PLAN['reps'],'Paired length')
        items.append(dict(**key,**score,delta_hit=float(z.mean()),mc_se_delta=float(z.std()/np.sqrt(len(z)))))
        for i,v in enumerate(x):
            paths.append(dict(**key,seed=s[i//PLAN['reps']],path=i%PLAN['reps'],estimate=float(v),
                              near=bool(near[i]),edge=bool(edge[i])))
        return near

    for target in ('rho','sigma'):
        ref = None
        for mode in ('original','complete','direct','precise'):
            def load(x):
                return panel(fs.raw_load(bank[solo.point(target,x)]),mode)
            near = add('panel',mode,fs.T,0.005 if mode=='precise' else 0.01,
                       estimate(target,load,draws),ref)
            if mode=='original':
                ref = near
                line, = [v for v in metrics if v['target']==target and v['method']=='PQBM_known'
                         and v['scenario']=='baseline']
                require(all(items[-1][k]==line[k] for k in ('hits','n','edge','rmse')),'Solo benchmark drift')
        for n in PLAN['lengths']:
            e = np.vstack([signs[:n],errors[:n]])
            for noise in PLAN['errors']:
                ref = None
                for diff in (True,False):
                    def load(x):
                        rho,s = solo.point(target,x)[:2]
                        return ar_load(rho,s,n,noise,diff)
                    near = add('direct','difference' if diff else 'level',n,noise,
                               estimate(target,load,e),ref)
                    if diff:
                        ref = near
                if noise==0:
                    states = load(solo.PLAN['baseline'][target])@e
                    add('direct','exact_support',n,noise,support(target,states),ref)
    return dict(panel_baseline_only=True,actual_data_added=False,replaces_gate=False,metrics=items),{
        'observation_comparison.csv':items,'observation_paths.csv':paths}
