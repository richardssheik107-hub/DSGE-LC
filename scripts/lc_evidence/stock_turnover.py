"""Inventory held for delivery: exact age accounting and fixed-rule diagnostics."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from . import stock_partition as sp, stock_turnover_support as extra
from .record import (HERE, VERIFY, check_hashes, close, fingerprints, finish, months,
                     private_directory, read, require, rows, write_json)

SPEC = HERE / 'stock_turnover_scope.json'
PLAN = read(SPEC)
OUT = VERIFY / 'lc_evidence_stock_turnover_20261220.json'
FILES = list(dict.fromkeys([*sp.FILES, sp.OUT, *extra.FILES, SPEC, Path(__file__).resolve()]))
R7 = tuple(f'R7_{k}' for k in range(8))
TOL = 1e-7


def panel(q, s, a):
    require(q.ndim == s.ndim == 1 and len(s) >= 2 and len(q) >= len(s) and
            np.isfinite(q).all() and np.isfinite(s).all() and
            min(q) > 0 and min(s) >= 0 and 0 < a <= 1, 'Survey, output or survival')


def uniform_box(q, s, a):
    """Largest c for which *every* 0 <= free_t <= c q_t works under fresh, L=2.

    Start with no pre-window goods at the first closing. End-of-month fresh
    stock can never exceed min(q,s). Old goods must be covered by last month's
    fresh non-free stock. The latest-first fill attains both bounds together.
    """
    panel(q, s, a)
    require(len(q) == len(s) and s[0] <= q[0], 'Need feasible initial production')
    fresh = np.minimum(s, q)
    old = np.maximum(0., s-q)
    limits = (fresh-np.r_[old[1:]/a, 0.])/q
    require(min(limits) >= 0, 'Even zero free stock violates two-month delivery')
    return float(min(limits)), int(np.argmin(limits))


def construct(q, s, a, f):
    """Assign held batches separately, including actual release of all age-two goods."""
    panel(q, s, a)
    require(len(q) == len(f) == len(s) and min(f) >= 0, 'Path')
    free = f*q
    old = np.maximum(s-q, 0.)
    new = s-free-old
    same_month = q-free-new
    last_free = a*np.r_[0., free[:-1]]
    age1 = a*np.r_[0., new[:-1]]-old
    age2 = a*np.r_[0., old[:-1]]
    scale = max(q)
    require(min(np.min(v) for v in (old, new, same_month, age1, age2)) >= -1e-10*scale,
            'Infeasible assignment')
    ship = same_month+last_free+age1+age2
    close(np.max(abs(ship-(q+a*np.r_[0., s[:-1]]-s)))/scale, 0.)
    return np.stack([free, new, old, same_month, last_free, age1, age2, ship], axis=1)


def lag_matrix(q, n, life, a):
    """Map fixed age curves to end stock per unit of current output."""
    i = np.arange(len(q)-n, len(q))
    j = np.arange(life)
    require(i[0] >= life-1 and min(q) > 0, 'Insufficient lag history')
    return a**j * q[i[:, None]-j] / q[i, None]


def solve(q, s, a, life, mode, goal, cap, fixed=None):
    """Lower bounds with all production cohorts and a free-goods account.

    A uniform-error problem imposes a common retention curve. The max-step
    problem matches all stocks and permits one curve per production cohort.
    The first q row is only used to bound carry into the earliest cohort.
    """
    panel(q, s, a)
    n, m = len(s), len(q)-1
    require(m == n+life-1 and life >= 1 and 0 <= cap <= 1, 'Cohort coverage')
    require(mode in PLAN['modes'] and goal in PLAN['targets'], 'Program')
    frozen = goal == 'uniform_error'
    count = 1 if frozen else m
    eye = np.eye(count*life+m+2)
    t, f = eye[-1], eye[:-1][-m-1:]
    r = eye[:count*life].reshape(count, life, -1)
    if frozen:
        r = np.broadcast_to(r, (m, life, len(t)))
    lhs, rhs = [], []

    def bound(A, b):
        A = np.atleast_2d(A)
        lhs.append(A)
        rhs.append(np.broadcast_to(b, (len(A),)))

    if fixed is None:
        bound(f, cap)
    else:
        require(fixed.shape == q.shape and min(fixed) >= 0 and max(fixed) <= cap, 'Fixed free')
        bound(f, fixed)
        bound(-f, -fixed)
    bound(r[:count, 0], 1.)
    for j in range(1, life):
        bound(r[:count, j]-r[:count, j-1], 0.)
    sell = r[:, 0]+f[1:]
    if mode == 'roll':
        sell = sell-(a*q[:-1]/q[1:])[:, None]*f[:-1]
    bound(sell, 1.)
    if not frozen:
        step = np.diff(r, axis=0).reshape(-1, len(t))
        bound(step-t, 0.)
        bound(-step-t, 0.)
    tx = np.arange(m-n, m)
    ages = np.arange(life)
    X = lag_matrix(q, n, life, a)
    booked = np.einsum('ij,ijk->ik', X, r[tx[:, None]-ages, ages])
    total = f[-n:]+booked
    target = s/q[-n:]
    band = t if frozen else 0.
    bound(total-band, target)
    bound(-total-band, -target)
    A, b = np.vstack(lhs), np.concatenate(rhs)
    fit = linprog(t, A_ub=A, b_ub=b, bounds=(0., None), method='highs',
                  options={'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9})
    require(fit.success, 'Infeasible cohort test, retain failed inputs')
    x, y = fit.x, -fit.ineqlin.marginals
    gap = float(abs(t@x+b@y))
    violation = max(float(max(A@x-b)), float(-min(x)), float(-min(t+A.T@y)), float(-min(y)), 0.)
    require(gap < TOL and violation < 1e-8, 'Primal or dual certificate')
    curve, share = r@x, f@x
    require(min(share) >= -TOL and max(share) <= cap+TOL, 'Free bounds')
    if fixed is not None:
        close(max(abs(fixed-share)), 0., TOL)
    # Independently replay physical quantities by cohort and actual dispatch.
    # Start one period before the first possible retained cohort.
    retained = np.zeros((m+1, life))
    free = share*q
    require(np.all(curve >= -TOL) and np.all(np.diff(curve, axis=1) <= TOL), 'Aging')
    for k in range(1, m+1):
        for j in range(min(k, life)):
            retained[k, j] = a**j*curve[k-1-j, j]*q[k-j]
    volume = free+retained.sum(axis=1)
    stock_release = a*retained[:-1].sum(axis=1)-retained[1:, 1:].sum(axis=1)
    liquid_sale = q[1:]+a*free[:-1]-free[1:]-retained[1:, 0]
    require(min(min(stock_release), min(liquid_sale)) >= -TOL*max(q), 'Negative dispatch')
    if mode == 'fresh':
        require(min(liquid_sale-a*free[:-1]) >= -TOL*max(q), 'Old free goods remain')
    close(max(abs(stock_release+liquid_sale-(q[1:]+a*volume[:-1]-volume[1:])))/max(q), 0.)
    error = max(abs((volume[-n:]-s)/q[-n:]))
    shift = np.max(abs(np.diff(curve, axis=0)))
    close(fit.fun, error if frozen else shift, TOL)
    close(shift if frozen else error, 0., TOL)
    return dict(value=float(fit.fun), gap=gap, violation=violation), x, y


def train(X, target, upper):
    """Small convex regression over a monotone curve by checking simplex faces."""
    require(len(X) == len(target) and 0 < upper <= 1, 'Curve constraints')
    # Weights parameterize the monotone curve. Free stock is handled separately.
    W = np.column_stack([np.zeros(len(X)), X.cumsum(axis=1)])
    best = np.inf
    for mask in range(1, 1 << W.shape[1]):
        keep = [i for i in range(W.shape[1]) if mask & (1 << i)]
        pivot = W[:, keep[0]]
        D = W[:, keep[1:]]-pivot[:, None]
        z = np.linalg.lstsq(D, target-upper*pivot, rcond=None)[0]
        weights = np.r_[upper-sum(z), z]
        if min(weights) < -1e-10:
            continue
        loss = np.sum((W[:, keep]@weights-target)**2)
        if loss < best:
            best = loss
            full = np.zeros(W.shape[1])
            full[keep] = weights
    curve = full[:0:-1].cumsum()[::-1]
    err = X@curve-target
    # Directional derivative to every vertex must be nonnegative.
    require(min(err@(upper*W-(X@curve)[:, None])) >= -1e-8, 'Fit is not optimal')
    return curve


def conditional(q, s, a, life, cut, free, cap):
    """Freeze the age curve at cut. Subsequent survey levels are never inputs."""
    panel(q, s, a)
    n = len(s)
    require(life < cut < n and len(free) == n and min(free) >= 0 and max(free) <= cap, 'Split')
    X = lag_matrix(q, n, life, a)
    curve = train(X[:cut], s[:cut]/q[-n:][:cut]-free[:cut], 1.-cap)
    return (free+X@curve)*q[-n:], curve


def scores(q, s, pred, cut):
    """Stock-level errors and volatility of implied changes, same denominator as 44e."""
    n = len(s)
    q = q[-n:]
    x = (pred[cut:]-s[cut:])/q[cut:]
    v = np.diff(pred)[cut-1:]/q[cut-1:-1]
    obs = np.diff(s)[cut-1:]/q[cut-1:-1]
    return dict(rmse=float(np.sqrt(np.mean(x*x))), mae=float(np.mean(abs(x))),
                volatility=float(v.std(ddof=1)), observed=float(obs.std(ddof=1)))


def risk(base, cap):
    summary = sp.mix.risk.validate(read(sp.mix.risk.OUT))
    require(summary['paths']['R7']['failed'] == 0, 'R7 path check')
    src = base/'机制复核_20261220/高阶独立路径/dynamic.csv'
    data = rows(src, summary['local_sha256']['dynamic.csv'])
    r = np.full((8, 69), np.nan)
    order_cap = 0.
    for row in data:
        if row['form'] != 'R7':
            continue
        i, j = int(row['path']), int(row['time'])
        require(0 <= i < 8 and 0 <= j < 69 and np.isnan(r[i, j]) and
                float(row['peak']) <= 1e-8, 'R7 point')
        r[i, j] = float(row['I'])/float(row['q'])
        order_cap = max(order_cap, float(row['C'])/float(row['q']))
    require(np.min(r) > 0, 'Positive R7')
    close(r.max(), cap)
    return dict(zip(R7, r, strict=True)), order_cap


def summarize(values):
    return [float(min(values)), float(max(values))]


def verify_box(q, s, a, paths, cal, dates, keys, ledger):
    n = len(s)
    c, j = uniform_box(q, s, a)
    checks = {'zero': np.zeros(n), 'upper': np.full(n, c), 'alternating': c*(np.arange(n)%2)}
    checks.update({k: v[-n:] for k, v in paths.items()})
    base_ship = None
    for name, f in checks.items():
        batch = construct(q, s, a, f)
        if base_ship is None:
            base_ship = batch[:, -1]
        close(max(abs(batch[:, -1]-base_ship))/max(q), 0.)
        for m, d, b in zip(keys, dates, batch, strict=True):
            ledger.append(dict(calendar=cal, survival=a, scenario=name, month=m, survey=d,
                               free=b[0], new=b[1], old=b[2], current_sale=b[3], prior_sale=b[4],
                               release_1=b[5], release_2=b[6], dispatch=b[7]))
    return dict(calendar=cal, survival=a, ceiling=c, binding=keys[j], cases=len(checks))



def two_dates(X, observed, limit, months):
    """Compare two end-stock restrictions without using any optimizer.

    Nonincreasing retention curves are nonnegative combinations of prefix
    columns. Thus a ratio for two dates cannot exceed the largest prefix ratio.
    """
    require(np.min(X) > 0 and len(months) == len(X) == len(observed), 'Witness dates')
    W = X.cumsum(axis=1)
    R = np.max(W[:, None, :]/W[None, :, :], axis=2)
    y = observed
    B = np.maximum(0., (y[:, None]-limit-R*y[None, :])/(1+R))
    i, j = np.unravel_index(np.argmax(B), B.shape)
    use = np.array([k < '2024-01' or k > '2024-03' for k in months])
    leave = [float(B[np.ix_(m, m)].max()) for m in np.eye(len(B)) == 0]
    return dict(pair=[months[i], months[j]], lower=float(B[i, j]), leave_one_min=min(leave),
                outside_2024Q1=float(B[np.ix_(use, use)].max()))


def programs(q, s, a, paths, cal, cap, proofs):
    records = []
    for life, mode, goal in product(PLAN['life'], PLAN['modes'], PLAN['targets']):
        data = q[-len(s)-life:]
        classes = {'zero': (0., None), 'R7x8': (cap, paths),
                   'up_to_cap': (cap, None), 'up_to_double': (2*cap, None)}
        keyset = dict(calendar=cal, survival=a, life=life, mode=mode, target=goal)
        row = dict(keyset)
        for label, (limit, draws) in classes.items():
            values = []
            for key, path in (draws or {label: None}).items():
                fixed = None if path is None else path[-len(data):]
                info, x, y = solve(data, s, a, life, mode, goal, limit, fixed)
                proofs.append(dict(**keyset, case=key, **info, primal=x.tolist(), dual=y.tolist()))
                values.append(info['value'])
            row[label] = summarize(values) if draws else values[0]
        if goal == 'uniform_error':
            X = lag_matrix(data, len(s), life, a)
            row['two_dates'] = [two_dates(X, s/q[-len(s):], f*cap, months(*PLAN['panel']))
                                for f in (0, 1, 2)]
        records.append(row)
    return records


def holdout(q, s, a, paths, cap, keys, detail):
    n = len(s)
    result = []
    previous = np.r_[s[0], s[:-1]]
    previous_ratio = previous*q[-n:]/np.r_[q[-n], q[-n:-1]]
    for date in PLAN['holdout_starts']:
        cut = keys.index(date)
        item = dict(start=date, training=cut, testing=n-cut, curves=[])
        for name, pred in (('stock', previous), ('ratio', previous_ratio)):
            item[name] = scores(q, s, pred, cut)
        for life in PLAN['life']:
            runs = {}
            for name, draw in {'zero': np.zeros(n), **paths}.items():
                pred, fitted = conditional(q, s, a, life, cut, draw[-n:], 0. if name == 'zero' else cap)
                runs[name] = scores(q, s, pred, cut)
                for k in range(n):
                    detail.append(dict(start=date, month=keys[k], life=life, scenario=name,
                                       observed=s[k], model=pred[k], stock=previous[k], ratio=previous_ratio[k],
                                       production=q[k-n], curve=fitted.tolist(), test=k >= cut))
            z = runs['zero']
            item['curves'].append(dict(life=life, zero=z,
                                       R7={k: summarize([runs[h][k] for h in R7]) for k in z}))
        result.append(item)
    return result


def validate(v):
    check_hashes(v, FILES)
    cap = sp.validate(read(sp.OUT))['cap']
    close(v['cap'], cap)
    require(v['plan'] == PLAN and v['programs'] == 528 and v['max_gap'] < TOL and
            v['max_violation'] < 1e-8, 'Coverage and dual check')
    for e, (cal, a) in zip(v['boxes'], product(PLAN['calendar'], PLAN['survival']), strict=True):
        require((e['calendar'], e['survival']) == (cal, a) and e['cases'] == 11 and
                e['ceiling'] >= 2*cap and e['binding'] in months(*PLAN['panel']), 'Box')
    grid = product(PLAN['calendar'], PLAN['survival'], PLAN['life'], PLAN['modes'], PLAN['targets'])
    for e, point in zip(v['grid'], grid, strict=True):
        require(tuple(e[k] for k in ('calendar', 'survival', 'life', 'mode', 'target')) == point,
                'Age grid')
        if e['target'] == 'uniform_error':
            for bound, label in zip(e['two_dates'], ('zero', 'up_to_cap', 'up_to_double'), strict=True):
                require(max(bound['leave_one_min'], bound['outside_2024Q1']) <= bound['lower']+TOL
                        and bound['lower'] <= e[label]+TOL, 'Independent cohort bound')
        lo, hi = e['R7x8']
        require(0 <= e['up_to_double'] <= e['up_to_cap']+TOL and
                e['up_to_cap'] <= min(e['zero'], lo)+TOL and 0 <= lo <= hi, 'Nested bounds')
    for e, date in zip(v['holdout'], PLAN['holdout_starts'], strict=True):
        require(e['start'] == date and e['training'] == months(*PLAN['panel']).index(date)
                and e['training']+e['testing'] == 27, 'Cut dates')
        for c, life in zip(e['curves'], PLAN['life'], strict=True):
            require(c['life'] == life and c['zero']['rmse'] >= c['zero']['mae'] >= 0,
                    'Score or lag')
            close(c['zero']['observed'], e['stock']['observed'])
            for key, (lo, hi) in c['R7'].items():
                require(0 <= lo <= hi, key)
            close(c['R7']['observed'][0], e['ratio']['observed'])
    extra.validate(v, PLAN)
    return v


def run(base, out):
    ref = sp.validate(read(sp.OUT))
    sp.mix.validate(read(sp.mix.OUT))
    cap = ref['cap']
    paths, order_cap = risk(base, cap)
    d, _, q, *_ = sp.mix.public_inputs(base)
    dates = months(*PLAN['panel'])
    n = len(dates)
    require(d[-n:] == dates and len(d) >= n+max(PLAN['life']), 'Production history')
    boxes, grid, ledger, proofs, tests = [], [], [], [], []
    detail, orders, order_proof, windows, weekly_proof = [], [], [], [], []
    for cal, a in product(PLAN['calendar'], PLAN['survival']):
        s, surveys = sp.stock(base, dates, cal == 'nearest', a)
        boxes.append(verify_box(q[-n:], s, a, paths, cal, surveys, dates, ledger))
        grid.extend(programs(q, s, a, paths, cal, cap, proofs))
        orders.extend(extra.orders(q, s, a, cal, cap, order_cap, order_proof))
        if cal == 'prior' and a == .99:
            tests = holdout(q, s, a, paths, cap, dates, detail)
    w = extra.weekly(base, cap, windows, weekly_proof)
    all_proof = order_proof+weekly_proof
    rec = validate(dict(sha256_lf=fingerprints(FILES), plan=PLAN, cap=cap, boxes=boxes, grid=grid,
                        supplement=extra.DESIGN, order_cap=order_cap, order_check=orders, weekly=w,
                        dispatch_programs=len(order_proof), weekly_programs=len(weekly_proof),
                        supplement_gap=max(t['gap'] for t in all_proof),
                        supplement_violation=max(t['violation'] for t in all_proof),
                        programs=len(proofs), max_gap=max(t['gap'] for t in proofs),
                        max_violation=max(t['violation'] for t in proofs), holdout=tests))
    return finish(private_directory(out), rec, {'batch.csv': ledger, 'certificates.csv': proofs,
                                                'conditional.csv': detail, 'orders.csv': order_proof,
                                                'week.csv': windows, 'weekly_lp.csv': weekly_proof})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base', type=Path)
    cli.add_argument('--out', type=Path)
    cli.add_argument('--publish', action='store_true')
    opt = cli.parse_args()
    if opt.base or opt.out:
        require(opt.base and opt.out, 'Supply two paths')
        report = run(opt.base, opt.out)
        if opt.publish:
            write_json(OUT, report)
    else:
        require(not opt.publish, 'Need licensed replay')
        report = validate(read(OUT))
    print(report['boxes'][0], report['programs'], report['max_gap'])
    print(report['grid'][0])
