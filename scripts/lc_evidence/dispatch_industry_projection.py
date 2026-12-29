"""#827. One post-hoc nested omission of the entire #823 seasonal/calendar block."""
from pathlib import Path

import numpy as np

from . import dispatch_industry_dynamics as dyn
from .record import ROOT, read, require

REG = ROOT/'references/lc_evidence_dispatch_industry_projection_20261229.json'
FILES = [*dyn.FILES, REG, Path(__file__).resolve(), ROOT/'tests/test_lc_dispatch_industry_projection.py']
TOL = 1.e-8


def split(full, drift=True):
    """#823 order: intercept, optional drift, 2 harmonics, 9 calendar, lags, signals."""
    i = 1 + int(drift)
    require(full.ndim == 2 and full.shape[1] in (i+14, i+15), 'Original two-signal columns')
    return np.column_stack((full[:, :i], full[:, i+11:])), full[:, i:i+11]


def _qr(matrix, n):
    """Training QR and test coordinates. No responses enter the hat vectors."""
    train = matrix[:n]
    scale = np.linalg.norm(train, axis=0)
    require(n >= matrix.shape[1]+5 and np.isfinite(matrix).all() and (scale > 0.).all(),
            'Identified training columns and residual degrees of freedom')
    a = train/scale
    s = np.linalg.svd(a, compute_uv=False)
    require(s[-1] > dyn.EPS*s[0], 'No generalized inverse for deficient designs')
    q,r = np.linalg.qr(a)
    test = np.linalg.solve(r.T, (matrix[n:]/scale).T).T
    return q,test


def nested(x, w, y, n):
    """Row weights on training outcomes, with the calendar block projected on X."""
    require(len(x) == len(w) == len(y) > n and w.shape[1] == 11 and np.isfinite(y).all(),
            'Common training and held rows')
    q,u = _qr(x, n)
    # W* - X* (X'X)^-1 X'W uses the training projection even at held dates.
    load = q.T @ w[:n]
    z = np.vstack((w[:n]-q@load, w[n:]-u@load))
    r,v = _qr(z, n)
    full,a = _qr(np.column_stack((x,w)), n)
    reduced = u @ (q.T @ y[:n])
    delta = v @ (r.T @ y[:n])
    error = float(np.max(abs(a@full.T - (u@q.T + v@r.T))))
    require(error <= TOL, 'Training weights agree row by row')
    def norm2(b):
        return np.sum(b*b, axis=1)
    leverage = dict(full=norm2(a), reduced=norm2(u), increment=norm2(v))
    return reduced, delta, leverage, error


def _decompose(x, w, y, first, old, new, old_loss, new_loss):
    n = first-3
    low,delta,h,weight_error = nested(x,w,y,n)
    dates = dyn.DATES[first:first+len(delta)]
    cross = float(2*np.mean((low-y[n:])*delta))
    delta2 = float(np.mean(delta**2))
    gap = old_loss['mse']-new_loss['mse']
    errors = dict(weights=weight_error,
                  prediction=float(max(np.max(abs(low-new)),np.max(abs(low+delta-old)))),
                  leverage=float(np.max(abs(h['full']-h['reduced']-h['increment']))),
                  decomposition=abs(gap-delta2-cross))
    require(all(v <= TOL for v in errors.values()), 'Nested score and leverage identities')
    def describe(v):
        return dict(mean=float(np.mean(v)), max=float(np.max(v)), month=dates[int(np.argmax(v))])
    summary = dict(mse_gap=gap, mae_gap=old_loss['mae']-new_loss['mae'], delta2=delta2,
                   cross=cross, leverage={k:describe(v) for k,v in h.items()}, errors=errors)
    detail = dict(month=list(dates), delta=delta.tolist(), leverage={k:v.tolist() for k,v in h.items()})
    return detail,summary


def _reduced(bundle, nominal, outcome, demand, end):
    t,full,y = dyn.specification(bundle,outcome,demand,1)
    x,w = split(full)
    all_rows = np.ones(len(t),bool)
    scenarios = {'main':dyn.regression(x,y,all_rows)[0]}
    # Same four original endpoints even though the short equation needs fewer.
    for name,(lo,hi) in dyn.blocks(end).items():
        scenarios[name] = dyn.regression(x,y,dyn.suppress(t,lo,hi))[0]
    for tag,data,drift in [('no_drift',bundle,False),('nominal',nominal,True)]:
        _,test,target = dyn.specification(data,outcome,demand,1,drift)
        scenarios[tag] = dyn.regression(split(test,drift)[0],target,all_rows)[0]
    stability = {k:dyn.signs(scenarios,i) for i,k in enumerate(dyn.TERMS)}
    first = 36 if end == 55 else 55
    window,history = dyn.transfer(x,y,t,first,end-1)
    private = dict(perturbations=scenarios,history=history)
    public = dict(lags={'1':scenarios['main']}, stability=stability, window=window,
                  controls={k:scenarios[k] for k in ('2020Q1','no_drift','nominal')})
    return private,public,x,w,y,first


def compute(values,calendar,end,tape,original):
    """Verify #823 in place, then evaluate the h=1 nested diagnostic on its original dates."""
    require(read(REG)['id'] == 827 and end in (55,69), 'Registered historical spans')
    saved,baseline = dyn.analyse(values,calendar,end)
    require(tape == saved and original == baseline, 'Frozen #823 histories, controls and scores')
    bundle = dyn.setup(values,calendar,end)
    nominal = dyn.setup(values,calendar,end,True)
    detail,summary = (dict(reduced={},blocks={}) for _ in range(2))
    for outcome in dyn.Y:
        for demand in dyn.D:
            key = outcome+'_'+demand
            reduced,public,x,w,y,first = _reduced(bundle,nominal,outcome,demand,end)
            detail['reduced'][key],summary['reduced'][key] = reduced,public
            detail['blocks'][key],summary['blocks'][key] = {},{}
            old_window,new_window = original[key]['window'],public['window']
            require(old_window['ok'] and new_window['ok'], 'All signed training rules must be estimable')
            old,new = tape[key]['history'],reduced['history']
            require(old['zero'] == new['zero'] and old['observed'] == new['observed']
                    and old_window['dates'] == new_window['dates'], 'Same scores and zero benchmark')
            features = dict(base=x[:,:-2], demand=x[:,:-1], ore=np.delete(x,-2,axis=1), both=x)
            for rule,design in features.items():
                rows,block = _decompose(design,w,y,first,old[rule],new[rule],
                                        old_window['loss'][rule],new_window['loss'][rule])
                detail['blocks'][key][rule] = rows
                summary['blocks'][key][rule] = block
    return detail,summary
