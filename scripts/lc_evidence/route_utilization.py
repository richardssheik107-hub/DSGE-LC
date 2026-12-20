"""Bound contributions of route-specific survey capacity and utilization on the 65c dates."""
import argparse
from pathlib import Path

import numpy as np

from . import route_calendar as rc
from .record import (VERIFY, check_hashes, close, fingerprints, finish, months,
                     private_directory, read, require, write_json)

la = rc.overlap.aligned
OUT = VERIFY/'lc_evidence_route_utilization_20261220.json'
FILES = [*rc.FILES, rc.OUT, Path(__file__).resolve()]
ROUTES = (*rc.ROUTES, 'total')
PARTS = ('quantity', 'capacity', 'utilization')
GRID = {f'{px}px_{pt:.2f}pt': (px, pt)
        for px in la.PLAN['chart_pixels'] for pt in la.PLAN['chart_points']}
PLAN = dict(routes=list(rc.ROUTES), levels=rc.PLAN['quantity'], changes=rc.PLAN['changes'],
            source='54e latest monthly flows, no recycling. Reported rates as Q/C. '
                   'Capacity is statistical monthly capacity, not a plant count.',
            clocks=rc.PLAN['prices'], leave=rc.PLAN['leave'], main=la.PLAN['main'],
            rounding_tonnes=.5, rounding_percentage_points=.5, grids=list(GRID),
            examples='Full-period capacity endpoints for each route separately, at one common '
                     'feasible rounding of all quantities. Not simultaneous across columns.',
            method='Log mean weights, centered price projection over shared monthly endpoints. '
                   'Outer bounds for weight error and total growth norm. '
                   'Composition = sum of route capacity terms minus total capacity term. '
                   'Conditional descriptive ranges, not confidence intervals or causal effects.')
TOL = 1.e-10


def means(x):
    """Consecutive logarithmic means, including equal endpoints."""
    x = np.asarray(x, float)
    require(x.ndim in (1, 2) and len(x) > 1 and np.isfinite(x).all() and x.min() > 0, 'Levels')
    step = np.diff(x, axis=0)/x[:-1]
    return x[:-1]*np.divide(step, np.log1p(step), out=np.ones_like(step), where=step != 0)


def constrain(low, high, sums):
    """Intersect each component with the sum interval less all other components."""
    a, b = np.exp(sums)
    lo = np.maximum(low, a[:, None]-(high.sum(1, keepdims=True)-high))
    hi = np.minimum(high, b[:, None]-(low.sum(1, keepdims=True)-low))
    require(np.all((0 < low) & (low <= high)) and np.all((0 < a) & (a <= b))
            and np.all(lo <= hi), 'Empty component')
    return lo, hi


def joined(x):
    return np.column_stack([x, x.sum(1)])


def fixed_endpoints(bands, ka, kb):
    """Exact per-month extrema at the fixed feasible flows; verify a completion for every endpoint."""
    a, b = bands[:, :, 0], bands[:, :, 1]
    lo, hi = constrain(a, b, (ka, kb))
    endpoints = np.stack([np.column_stack((lo, np.exp(ka))), np.column_stack((hi, np.exp(kb)))])
    for target in endpoints:
        for j in range(target.shape[1]):
            x, y = a.copy(), b.copy()
            if j < a.shape[1]:
                x[:, j] = y[:, j] = target[:, j]
            size = (y-x).sum(1)
            total = np.clip(target[:, j] if j == a.shape[1] else np.exp(ka), x.sum(1), y.sum(1))
            s = np.divide(total-x.sum(1), size, out=np.zeros_like(size), where=size != 0)
            c = x+s[:, None]*(y-x)
            require(np.all((c >= a-1.e-6) & (c <= b+1.e-6))
                    and np.all((total >= np.exp(ka)-1.e-6) & (total <= np.exp(kb)+1.e-6))
                    and np.max(abs(joined(c)[:, j]-target[:, j])) < 1.e-6, 'Endpoint completion')
    return np.log(endpoints)


def capacity_examples(v, levels, endpoints, keep):
    """Attained separately for each route by choosing each month's endpoint once."""
    q = np.diff(np.log(levels[:, -1]))[keep]
    weights = means(levels)/means(levels[:, -1])[:, None]
    a = coefficients(v, weights)
    low, high = endpoints
    values = []
    for sign in (1, -1):
        path = np.where(sign*a >= 0, low, high)
        values.append(v @ (weights*np.diff(path, axis=0))/np.linalg.norm(q-q.mean()))
    return np.column_stack(values)


def design(source, px, pt):
    (yl, yh, kl, kh, y, ka, kb), detail = la.ledger(source, px, pt)
    require([r['month'] for r in detail] == months(*PLAN['levels'])
            and la.PLAN['measured'] == PLAN['routes'], 'Survey alignment')
    raw = np.array([[q for q, _ in r['process']] for r in detail])
    records = np.array([[limits for _, limits in r['process']] for r in detail])
    rate, idle = records[:, :, 0], records[:, :, 1]
    bands = np.array([[la.d.joint_bounds(la.d.span(q, .5), *bounds)
                       for q, bounds in r['process']] for r in detail])
    cl, ch = constrain(bands[:, :, 0], bands[:, :, 1], (kl, kh))
    ql, qh = constrain(raw-.5, raw+.5, (yl, yh))
    ul = np.maximum.reduce([rate[:, :, 0], ql/ch, 1-idle[:, :, 1]/cl])
    uh = np.minimum.reduce([rate[:, :, 1], qh/cl, 1-idle[:, :, 0]/ch])
    require(np.all((0 < ul) & (ul <= uh) & (uh < 1)), 'Empty utilization')
    # One feasible path only for checking the outer box and the additive identities.
    k = np.log((np.exp(ka)+np.exp(kb))/2)
    sd = np.std(np.diff(y))
    check = la.disaggregate(k, detail, np.std(np.diff(k))/sd,
                            np.std(np.diff(y-k))/sd, 'interval_check', 0)
    q, c = [joined(np.array([[r[name+field] for name in rc.ROUTES] for r in check]))
            for field in ('_Q', '_C')]
    witness = np.log([q, c, q/c])
    lo = np.stack([np.column_stack((np.log(z), t))
                   for z, t in ((ql, yl), (cl, kl), (ul, yl-kh))])
    hi = np.stack([np.column_stack((np.log(z), t))
                   for z, t in ((qh, yh), (ch, kh), (uh, yh-kl))])
    require(np.all((lo <= witness+TOL) & (witness <= hi+TOL)), 'Invalid witness')
    # Monotonicity of the logarithmic mean in both endpoints.
    center = means(joined(raw))/means(raw.sum(1))[:, None]
    wlo = np.column_stack([means(ql)/means(np.exp(yh))[:, None], np.ones(len(y)-1)])
    whi = np.column_stack([means(qh)/means(np.exp(yl))[:, None], np.ones(len(y)-1)])
    weights = means(q)/means(q[:, -1])[:, None]
    require(np.all((wlo <= weights+TOL) & (weights <= whi+TOL)), 'Weight interval')
    error = np.maximum(abs(center-wlo), abs(whi-center))
    actual = np.diff(witness, axis=1)*weights
    require(np.max(abs(actual[0]-actual[1]-actual[2])) < TOL
            and np.max(abs(actual[0, :, :-1]-rc.split(q[:, :-1])[1])) < TOL, 'Route identity')
    extrema = fixed_endpoints(np.stack([r['bands'] for r in detail]), ka, kb)
    return (raw, lo, hi, center, error, actual), q, extrema


def projection(p, keep):
    p, keep = np.asarray(p, float), np.asarray(keep)
    require(p.ndim == 1 and keep.dtype == bool and keep.shape == p.shape and keep.sum() >= 2
            and np.isfinite(p).all() and np.ptp(p[keep]) > 0, 'Price variation')
    v = np.zeros_like(p)
    v[keep] = p[keep]-p[keep].mean()
    return v/np.linalg.norm(v)


def coefficients(v, weight):
    """Transpose of the first-difference map, including omitted changes with zero weight."""
    b = v[:, None]*weight
    return np.vstack([-b[0], b[:-1]-b[1:], b[-1]])


def weight_margin(v, low, high, error):
    swing = np.maximum(abs(high[1:]-low[:-1]), abs(low[1:]-high[:-1]))
    return abs(v) @ (error*swing)


def support(v, low, high, weight, error):
    """Linear support after collecting both appearances of each monthly endpoint."""
    require(low.shape == high.shape == (len(v)+1, weight.shape[1])
            and weight.shape == error.shape and len(v) == len(weight)
            and np.all(low <= high) and np.all(error >= 0), 'Support dimensions')
    a = coefficients(v, weight)
    # Uncertain weights can depend on the same quantities as the log differences.
    # Relax only this product, allowing either sign of the deviation in each row.
    margin = weight_margin(v, low, high, error)
    return np.stack([np.minimum(a*low, a*high).sum(0)-margin,
                     np.maximum(a*low, a*high).sum(0)+margin], axis=1)


def mixture_support(v, low, high, weight, error):
    """Enclose sum of route capacity contributions less the aggregate one.

    ln(sum C_i) uses the same C_i as the three other logs. Combine their slopes
    before bounding deviations. Bound log(1+x)-x at both ends, with maximum 0.
    """
    require(np.all(weight[:, -1] == 1) and np.all(error[:, -1] == 0), 'Aggregate weight')
    a = coefficients(v, weight)
    a[:, -1] *= -1
    c, d = np.exp(low), np.exp(high)
    mid = joined((c[:, :-1]+d[:, :-1])/2)
    constant = (a*np.log(mid)).sum()
    gradient = a[:, :-1]/mid[:, :-1] + (a[:, -1]/mid[:, -1])[:, None]
    linear = (abs(gradient)*(d[:, :-1]-c[:, :-1])/2).sum()
    def remainder(x):
        u = (x-mid)/mid
        return np.log1p(u)-u
    r = a*np.minimum(remainder(c), remainder(d))
    radius = linear + weight_margin(v, low, high, error).sum()
    return (constant-radius+np.minimum(r, 0).sum(), constant+radius+np.maximum(r, 0).sum())


def norm_box(keep, low, high):
    """Norm of centered selected changes. Orthogonal centering cannot enlarge the error."""
    mid, radius = (low+high)/2, (high-low)/2
    q = np.diff(mid)[keep]
    scale = np.linalg.norm(q-q.mean())
    bound = np.linalg.norm((radius[1:]+radius[:-1])[keep])
    require(np.all(high >= low) and scale > bound, 'Uncertain denominator includes zero')
    return scale-bound, scale+bound


def intersection(a, b):
    low, high = max(a[0], b[0]), min(a[1], b[1])
    require(low <= high, 'Empty additive intersection')
    return np.array([low, high])


def subtract(a, b):
    return a-b[::-1]


def decompose(data, price, keep):
    raw, lo, hi, center, error, actual = data
    v = projection(price, keep)
    scale = norm_box(keep, lo[0, :, -1], hi[0, :, -1])
    bounds = np.stack([[la.divided(*pair, *scale)
                        for pair in support(v, a, b, center, error)]
                       for a, b in zip(lo, hi, strict=True)])
    bounds += np.array([-TOL, TOL])
    quantity, capacity, usage = bounds
    for j in range(len(ROUTES)):
        capacity[j] = intersection(capacity[j], subtract(quantity[j], usage[j]))
        usage[j] = intersection(usage[j], subtract(quantity[j], capacity[j]))
    # D(sum w dlog C_i) - D(dlog sum C_i) = D(dlog U) - D(sum w dlog U_i).
    mix = intersection(subtract(capacity[:-1].sum(0), capacity[-1]),
                       subtract(usage[-1], usage[:-1].sum(0)))
    joint = mixture_support(v, lo[1], hi[1], center, error)
    mix = intersection(mix, np.array(la.divided(*joint, *scale))+[-TOL, TOL])
    q = actual[0, keep, -1]
    witness = (v @ actual)/np.linalg.norm(q-q.mean())
    require(np.all((bounds[:, :, 0] <= witness) & (witness <= bounds[:, :, 1])),
            'Excluded feasible path')
    gap = witness[1, :-1].sum()-witness[1, -1]
    close(gap, witness[2, -1]-witness[2, :-1].sum(), TOL)
    require(mix[0] <= gap <= mix[1], 'Composition bridge')
    changes, shares = rc.split(raw)
    printed = rc.contribution(price[keep], changes[keep], shares[keep])[0]
    return bounds, mix, witness, gap, printed


def summary(bounds, mix):
    return {name: dict(zip(PARTS, limits.tolist(), strict=True))
            for name, limits in zip(ROUTES, bounds.transpose(1, 0, 2), strict=True)} | {
        'composition': mix.tolist()}


def envelope(series):
    return np.stack([series[..., 0].min(axis=0), series[..., 1].max(axis=0)], axis=-1)


def audit_clock(data, price, reference, name, clock, label):
    design_data, fixed, extrema = data
    dates = months(*PLAN['changes'])
    stored, detail = [], []
    for j, omit in enumerate(['full', *dates]):
        keep = np.arange(len(dates)) != j-1
        limits, mix, witness, gap, printed = decompose(design_data, price, keep)
        if j == 0:
            examples = capacity_examples(projection(price, keep), fixed, extrema, keep)
            require(np.all((limits[1, :, 0] <= examples[:, 0]) & (examples[:, 0] <= examples[:, 1])
                           & (examples[:, 1] <= limits[1, :, 1])), 'Feasible extrema excluded')
        stored.append((limits, mix, printed))
        common = dict(grid=label, quote=name, price=clock, omit=omit, n=int(keep.sum()))
        for i, route in enumerate(ROUTES):
            for r, part in enumerate(PARTS):
                low, high = limits[r, i]
                detail.append(dict(**common, route=route, measure=part, low=low, high=high,
                                   feasible_check_only=witness[r, i]))
        detail.append(dict(**common, route='all', measure='composition', low=mix[0], high=mix[1],
                           feasible_check_only=gap))
    limits, mix, printed = stored[0]
    for route in ROUTES:
        close(printed[route], reference['full']['monthly'][clock][route], TOL)
        a = [d[2][route] for d in stored[1:]]
        prior = reference['leave']['monthly'][clock][route]
        close(min(a), prior['low'], TOL)
        close(max(a), prior['high'], TOL)
    leave, gaps = [np.stack([d[i] for d in stored[1:]]) for i in range(2)]
    return dict(full=summary(limits, mix), leave=summary(envelope(leave), envelope(gaps)),
                fixed_capacity_examples=dict(zip(ROUTES, examples.tolist(), strict=True))), detail


def valid_pair(a):
    require(isinstance(a, list) and len(a) == 2 and np.isfinite(a).all() and a[0] <= a[1],
            'Interval endpoints')


def validate(result):
    check_hashes(result, FILES)
    rc.validate(read(rc.OUT))
    require(result['plan'] == PLAN and list(result['cases']) == list(GRID), 'Grid design')
    for cases in result['cases'].values():
        require(list(cases) == list(PLAN['clocks']), 'Quote rules')
        for clocks in cases.values():
            require(list(clocks) == list(rc.CLOCKS), 'Date alignment')
            for sample in clocks.values():
                require(list(sample) == ['full', 'leave', 'fixed_capacity_examples'], 'Robustness')
                examples = sample['fixed_capacity_examples']
                require(list(examples) == list(ROUTES), 'Missing examples')
                for key, pair in examples.items():
                    valid_pair(pair)
                    low, high = sample['full'][key]['capacity']
                    require(low <= pair[0] <= pair[1] <= high, 'Capacity examples outside range')
                for block in (sample['full'], sample['leave']):
                    require(list(block) == [*ROUTES, 'composition'], 'Route coverage')
                    valid_pair(block['composition'])
                    for route in ROUTES:
                        table = block[route]
                        require(list(table) == list(PARTS), 'Missing route component')
                        for pair in table.values():
                            valid_pair(pair)
                        q, k, u = np.array(list(table.values()))
                        intersection(q, k+u)
                    allq, allk, allu = np.array(list(block['total'].values()))
                    parts = np.stack([list(block[key].values()) for key in rc.ROUTES]).sum(0)
                    intersection(allq, parts[0])
                    intersection(block['composition'], intersection(
                        subtract(parts[1], allk), subtract(allu, parts[2])))
    return result


def run(base, e, out):
    prior = rc.validate(read(rc.OUT))
    sig = fingerprints(FILES)
    source = la.inputs(base, e/'产能口径'/'正式核验')
    prices = la.price_clocks(base, source)
    cases, rows = {}, []
    for label, grid in GRID.items():
        data = design(source, *grid)
        cases[label] = {}
        for name, rule in PLAN['clocks'].items():
            p, lag = prices[rule]
            require(np.array_equal(p[:-1], lag[1:]), 'Price lag')
            cases[label][name] = {}
            for clock, changes in zip(rc.CLOCKS, (p, lag), strict=True):
                record, table = audit_clock(data, changes, prior['cases'][name], name, clock, label)
                cases[label][name][clock] = record
                rows.extend(table)
    require(len(rows) == 6*2*2*28*13, 'Incomplete grid')
    result = validate(dict(plan=PLAN, sha256_lf=sig, cases=cases))
    private_directory(out)
    return finish(out, result, {'bounds.csv': rows})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'e', 'out'):
        cli.add_argument('--'+key, type=Path, required=True)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    answer = run(args.base, args.e, args.out)
    if args.publish:
        write_json(OUT, answer)
    for grid, data in answer['cases'].items():
        print(grid, data['average']['now']['full']['mica'])
