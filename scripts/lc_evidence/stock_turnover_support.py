"""Additional restrictions from observed dispatch and dated production windows."""
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import weekly_link_inputs as wk
from .record import close, intake, require

FILES = [*wk.FILES, Path(__file__).resolve()]
DESIGN = dict(second=[0., .25, .5], processing=[0., .5, 1.], weeks=[4, 8, 12],
              scope='Exploratory checks added after the monthly turnover grid. All reserved or '
                    'customer stock must correspond to orders already placed. Processing is made '
                    'and delivered on the due date. Cap on orders is optional and never fitted. '
                    'Omit one stock observation and both adjacent dispatch constraints, no splicing. '
                    'Weekly dates require an extra prior observation and all seven-day spacings. '
                    'Four-week output normalizes the weekly comparison. No weekly loss.')
TOL = 1e-8


def certificate(A, b):
    """Nonnegative LP variables with the objective in the final column."""
    c = np.eye(A.shape[1])[-1]
    r = linprog(c, A_ub=A, b_ub=b, bounds=(0., None), method='highs',
                options={'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9})
    require(r.success, 'Unsolved LP')
    x, y = r.x, -r.ineqlin.marginals
    gap = float(abs(r.fun+b@y))
    violation = max(float(max(A@x-b)), float(-min(x)), float(-min(c+A.T@y)), float(-min(y)), 0.)
    require(max(gap, violation) < TOL, 'LP residuals')
    return dict(value=float(r.fun), gap=gap, violation=violation, x=x.tolist(), y=y.tolist())


def dispatch(q, s, a, late, toll, cap, omit=None):
    """Minimize peak required free-stock share using necessary conditions alone.

    q has one extra leading observation. s[0]..s[n-3] have both future due
    dates inside the panel. Orders run from -1 through n-2, and dispatch
    from 1 through n-1. No extrapolation of shipments beyond the panel.
    """
    n = len(s)
    require(n >= 4 and len(q) == n+1 and min(q) > 0 and min(s) >= 0, 'Order sample')
    require(0 <= late < 1 and 0 <= toll <= 1 and 0 < a <= 1, 'Contract')
    require(cap is None or cap >= 0, 'Order cap')
    require(omit is None or 0 <= omit < n, 'Date')
    V = np.eye(n+1)
    t = V[-1]
    orders = q[:-1, None]*V[:-1]
    due = (1-late)*orders[1:]+late*orders[:-1]
    room = (1-toll)*(due[:-1]/a+late*orders[1:-1]/(a*a))
    disp = q[2:]+a*s[:-1]-s[1:]
    require(min(disp) >= 0, 'Negative shipment')
    keep = np.ones(n, dtype=bool)
    if omit is not None:
        keep[omit] = False
    both = keep[1:] & keep[:-1]
    active = keep[:-2]
    sales = due/q[2:, None]
    A = [sales[both], toll*sales, (-room/q[1:-2, None]-t)[active]]
    b = [(disp/q[2:])[both], np.ones(n-1), (-s[:-2]/q[1:-2])[active]]
    if cap is not None:
        A.append(V[:-1])
        b.append(np.full(n, cap))
    r = certificate(np.vstack(A), np.concatenate(b))
    # Verify clocks without matrix algebra.
    C = q[:-1]*np.array(r['x'][:-1])
    trace = []
    for k in range(n-1):
        arriving = (1-late)*C[k+1]+late*C[k]
        if both[k]:
            require(arriving <= disp[k]+TOL*q[k+2], 'Arrival exceeds plant shipment')
        require(toll*arriving <= q[k+2]*(1+TOL), 'Processing exceeds output')
        if k < n-2 and active[k]:
            covered = (1-toll)*(arriving/a+late*C[k+1]/(a*a))
            trace.append((s[k]-covered)/q[k+1])
    close(r['value'], max(0., max(trace)), TOL)
    return r


def orders(q, s, a, cal, stock_cap, order_cap, detail):
    """Unconditional order-ratio requirement and dispatch-constrained stock floor."""
    q = q[-len(s)-1:]
    results = []
    for late, toll in product(DESIGN['second'], DESIGN['processing']):
        unit = (1-toll)*(((1-late)*q[1:-2]+late*q[:-3])/a+late*q[1:-2]/a**2)
        need = np.maximum(s[:-2]-stock_cap*q[1:-2], 0.)
        floor = None if toll == 1 else float(max(need/unit))
        item = dict(calendar=cal, survival=a, second=late, processing=toll, order_floor=floor)
        for label, cap in (('unbounded', None), ('R7_limit', order_cap)):
            values = []
            for omit in [None, *range(len(s))]:
                fit = dispatch(q, s, a, late, toll, cap, omit)
                detail.append(dict(calendar=cal, survival=a, second=late, processing=toll,
                                   order=label, omit=omit, **fit))
                values.append(fit['value'])
            require(max(values[1:]) <= values[0]+TOL, 'Relaxation error')
            item[label] = dict(full=values[0], leave=[min(values[1:]), max(values[1:])])
        results.append(item)
    return results


def exact_weeks(q, s, length):
    """Every production interval must have two observed consecutive endpoints."""
    days = list(q)
    require(days == sorted(days) and length >= 1, 'Weekly clock')
    for k, date in enumerate(days):
        if k >= length and date in s and all(
                date-j*wk.WEEK == days[k-j] for j in range(1, length+1)):
            yield date, [q[days[k-j]] for j in range(length)], s[date]


def fixed_error(X, y, cap):
    """Allow any free stock between zero and cap, independently by date.

    Ignoring account-flow and release restrictions makes this a lower bound.
    The fixed age coefficients lie between zero and one and cannot increase.
    """
    L = X.shape[1]
    V = np.eye(L+1)
    t = V[-1]
    R = X@V[:-1]
    A = np.vstack([V[0], np.diff(V[:-1], axis=0), R-t, -R-t])
    b = np.r_[1., np.zeros(L-1), y, cap-y]
    fit = certificate(A, b)
    r = np.array(fit['x'][:-1])
    close(fit['value'], max(0., max(X@r-y), max(y-X@r-cap)), TOL)
    return fit


def weekly(base, cap, windows, proofs):
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    qty = wk.seasonal(intake(home, 'weekly_production.csv'), wk.QKEYS)
    inv = wk.seasonal(intake(home, 'lc_inventory.csv'), wk.SKEYS)
    q = {d: v['total_t'] for d, v in qty.items()}
    s = {d: v['smelter_t'] for d, v in inv.items()}
    out = []
    for L in DESIGN['weeks']:
        dates, batches, stock = zip(*exact_weeks(q, s, L))
        Q = np.asarray(batches)
        den = Q[:, :4].sum(axis=1)
        X = Q/den[:, None]
        y = np.asarray(stock)/den
        gap = y-X.sum(axis=1)
        for d, z, g, b in zip(dates, y, gap, batches, strict=True):
            windows.append(dict(weeks=L, date=d, ratio=z, gap=g, production=b, stock=s[d]))
        v = dict(weeks=L, n=len(dates), first=str(dates[0]), last=str(dates[-1]),
                 max_shortage=float(max(0., max(gap))),
                 worst=str(dates[np.argmax(gap)]) if max(gap) > 0 else None, scenarios=[])
        for k in (0, 1, 2):
            test = fixed_error(X, y, k*cap)
            proofs.append(dict(weeks=L, multiple=k, **test))
            v['scenarios'].append(dict(multiple=k, excess=int(sum(gap > k*cap+TOL)),
                                       fixed_error=test['value']))
        out.append(v)
    return dict(outputs=len(q), matched=len(set(s) & set(q)), panels=out)


def validate(r, plan):
    require(r['supplement'] == DESIGN and r['order_cap'] > 0, 'Additional tests')
    expected = product(plan['calendar'], plan['survival'], DESIGN['second'], DESIGN['processing'])
    for item, args in zip(r['order_check'], expected, strict=True):
        require(tuple(item[k] for k in ('calendar', 'survival', 'second', 'processing')) == args,
                'Dispatch grid')
        require((item['order_floor'] is None) == (args[-1] == 1) and
                item['unbounded']['full'] <= item['R7_limit']['full']+TOL, 'Screening bound')
        for key in ('unbounded', 'R7_limit'):
            lo, hi = item[key]['leave']
            require(0 <= lo <= hi <= item[key]['full']+TOL, 'One-point relaxation')
    require(r['dispatch_programs'] == 2016 and r['weekly_programs'] == 9 and
            max(r['supplement_gap'], r['supplement_violation']) < TOL, 'Certificate counts')
    series = r['weekly']
    prior = series['matched']
    for panel, length in zip(series['panels'], DESIGN['weeks'], strict=True):
        require(panel['weeks'] == length and 0 < panel['n'] <= prior, 'Window count')
        prior = panel['n']
        last = float('inf')
        for item, k in zip(panel['scenarios'], (0, 1, 2), strict=True):
            err = item['fixed_error']
            require(item['multiple'] == k and err <= last+TOL and 0 <= item['excess'] <= prior
                    and err >= panel['max_shortage']-k*r['cap']-TOL, 'Weekly relaxation')
            last = err
