"""#895. Independent bounds in log units, for #875's two months only.
No filesystem, case-specific numerical values or model imports. For each of the
original 64 parent/child addresses allow an independent choice of the first
notice d in [0,1]^8 and one rho in [0,1]. Notices later are rho*d and rho^2*d.
Use the original Q test. Only claim a tight bound if primal and global dual
match. The endpoint primal is heuristic; the quadratic certificate is not.
"""
from itertools import product

import numpy as np


def _peak(coeff):
    """Maximum of each real quadratic on [0,1], ascending powers."""
    u, v, w = np.asarray(coeff).T
    # Endpoints always suffice for a convex polynomial.
    where = np.where(v + w > 0., 1., 0.)
    vertex = np.clip(-v/(2.*np.where(w < 0., w, 1.)), 0., 1.)
    rho = np.where(w < 0., vertex, where)
    return u + rho*(v + rho*w)


def _witness(base, g, low, high, column, rho, corners):
    """Return dual bound and (if feasible) primal at a candidate persistence."""
    capacity = base[1] - low
    rate = -g[:,1,:]
    gain = g[:,column,:]
    powers = np.array([1., rho, rho*rho])
    cost, value = rate @ powers, gain @ powers
    # For this rho the objective conditioned on Q >= low is fractional
    # knapsack. Use the cutoff as multiplier even if Q <= high fails.
    order = np.argsort(-(value/cost), kind='stable')
    d = np.zeros(8)
    lam, residual = 0., capacity
    for i in order:
        if value[i] <= 0.:
            break
        d[i] = min(1., max(0., residual/cost[i]))
        residual -= d[i]*cost[i]
        if residual <= 1.e-13:
            lam = value[i]/cost[i]
            break
    # For ALL rho, feasible d: score <= base + lam*capacity +
    # d.(gain-rent*rate). At fixed rho the latter is linear on a box.
    vertex = _peak(corners @ (gain - lam*rate)).max()
    upper = base[column] + lam*capacity + vertex
    q = base[1] - d @ cost
    witness = dict(value=float(base[column] + d @ value), rho=rho, d=d.tolist(),
                   q=float(q), multiplier=float(lam))
    if not low - 1.e-12 <= q <= high + 1.e-12:
        witness = None
    return float(upper), witness


def bound(raw, actual):
    """Return Q-conditioned marginal upper bounds, not a joint fit.

    raw is eight parsed H JSON dictionaries in parent order. actual is
    (log spot change, log production change, log plant-stock change, basis,
    first mark return, second mark return), all unscaled. IDs are zero based.
    summary and witness are separated so a public report can omit addresses.
    In October there are no Q-compatible addresses, hence upper=None.
    January's three global primal values attain the reported outer limits.
    """
    y = np.asarray(actual, dtype=float)
    base = np.asarray([r['base'] for r in raw], dtype=float)
    total = np.asarray([r['total'] for r in raw], dtype=float)
    if (y.shape != (6,) or base.shape != (8,8,13) or total.shape != (8,24,8,13)
            or not all(np.isfinite(z).all() for z in (y,base,total))
            or abs(y[1]) <= .01 + 1.e-10):
        raise ValueError('Expected full #875 addresses and one sign on the output band')
    # parent, affected address, input notice, column, polynomial power
    g = total.reshape(8,3,8,8,13).transpose(0,3,2,4,1)
    low, high = y[1] - .01, y[1] + .01
    corners = np.array(list(product((0.,1.),repeat=8)))
    qmax = float(_peak(g[:,:,:,1,:].reshape(-1,3)).max())
    if qmax >= -1.e-10:
        raise ValueError('The strict sign certificate does not apply')
    # The box d=0 maximizes output; the all-one box vertex minimizes it
    # after selecting a single minimizing rho for that vertex.
    drop = _peak(-g[:,:,:,1,:].sum(2).reshape(-1,3)).reshape(8,8)
    ok = (base[:,:,1] >= low) & (base[:,:,1] - drop <= high)
    count = int(ok.sum())
    summary = dict(q_slope_max=qmax, q_possible=count)
    witnesses = {}
    for label, column, obs in [('leg1',8,4), ('leg2',9,5), ('inventory',2,2)]:
        candidates, bounds = [], []
        for k, s in zip(*np.where(ok)):
            # Both attempts give global bounds. Neither assumes that
            # optimal persistence must be an endpoint.
            trials = [_witness(base[k,s],g[k,s],low,high,column,rho,corners)
                      for rho in (0.,1.)]
            bounds.append(min(z for z,_ in trials))
            for _,w in trials:
                if w is not None:
                    candidates.append(dict(parent=int(k), address=int(s), **w))
        upper = max(bounds, default=None)
        best = max(candidates, key=lambda z:z['value'], default=None)
        error = None if best is None else float(upper - best['value'])
        if error is not None and error < -1.e-11:
            raise ArithmeticError('A feasible witness exceeds the upper bound')
        summary[label] = dict(upper=upper, tight=error is not None and abs(error) <= 1.e-11,
                              certificate_gap=error, below_band=None if not count
                              else float(y[obs] - .01 - upper))
        witnesses[label] = best
    return dict(summary=summary, witness=witnesses)
