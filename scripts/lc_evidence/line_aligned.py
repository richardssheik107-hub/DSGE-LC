"""Compare the 288 archived start designs to the three-process volume and capacity window."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, lsq_linear

from . import line_denominator as d, start_rigidity as st, plan_clock as pc
from .record import (VERIFY, check_hashes, close, digest, finish, fingerprints,
                     measurement, months, private_directory, read, require, rows, write_json)

o = d.obs
OUT = VERIFY/'lc_evidence_line_aligned_20261220.json'
FILES = list(dict.fromkeys([*pc.FILES, *st.FILES, st.OUT, *d.FILES, d.OUT, Path(__file__).resolve()]))
GRID = [(a, b) for a in (.05,.075,.08,.10,.15,.20,.25) for b in (0.,.1,.25,.5,1.)]
PLAN = dict(weights=[.1, .1], first=37, end=64, levels=d.LEVELS, measured=['sc', 'mica', 'salt'],
            chart_pixels=[1, 3, 5], chart_points=[.12, .50], main=[3, .12], certificate_tol=1.e-8,
            scope='Price and volume, not announced plans. Industrial monthly nameplate proxy. '
                  'Post hoc expected local moments. No parameter or shock change. '
                  'Witnesses prove only capacity and utilization variance compatibility.')


def inputs(base, records):
    reference = d.validate(read(d.OUT))
    require(read(records/'audit.json') == reference, 'Wrong chart audit')
    def read_archive(name):
        return rows(records/name, reference['local_sha256'][name])
    charts, process = read_archive('reports.csv'), read_archive('process.csv')
    table = {(r['month'], r['route']): r for r in process if r['closed'] == 'True'}
    require(len(table) == 54, 'Missing process observations')
    home = base/'第一阶段_产业依据与方程检验'/'研究复核'
    data = o.cap.vintages(home)['latest'][:28]
    panel = o.routes.setup.po.sp.sc.panel(base)
    require([r['month'] for r in data] == [r['month'] for r in panel[2:30]] == d.LEVELS,
            'Unaligned quantity series')
    price = np.diff(np.log([float(r['monthly_spot'])/float(r['cpi']) for r in panel]))
    return data, table, charts, reference['editions'], price[2:29], price[1:28]


def route_bounds(row, image, key, pixels):
    q, u = [float(row[k]) for k in o.cap.ROUTES[key]]
    low, high = d.span(u, .5)
    capacity = idle = (0., np.inf)
    if image:
        if image['capacity']:
            capacity = d.span(float(image['capacity']), pixels*50000/249)
        if image['idle_pct']:
            a, b = d.span(100-float(image['idle_pct']), pixels*100/185)
            low, high = max(low, a), min(high, b)
        if image['idle_t']:
            idle = d.span(float(image['idle_t']), pixels*30000/185)
    bounds = ((low/100, high/100), idle, capacity)
    return q, bounds


def intersection(ranges):
    return max(x[0] for x in ranges), min(x[1] for x in ranges)


def ledger(source, pixels, pt):
    data, table, plots, editions, p, lag = source
    dt = {r['issue']: r['tonne_err'] for r in editions if r['base'] == 'latest' and r['error_pt'] == pt}
    require(len(dt) == 7, 'Publication coverage')
    bounds, detail = [], []
    for i, row in enumerate(data):
        t = row['month']
        shown = [z for z in plots if z['month'] == t and z['C']]
        C = intersection([d.span(float(z['C']), dt[z['issue']]) for z in shown])
        total = float(row['total_t'])
        recycle = float(row['recycle_t'])
        all_q = intersection([d.span(total, .5)] +
                             [d.span(float(z['Q']), dt[z['issue']]) for z in shown])
        parts = [route_bounds(row, table.get((t, key)), key, pixels) for key in PLAN['measured']]
        q = np.array([z[0] for z in parts])
        # Rounded total and four rounded flows have a one-ton discrepancy once.
        # A symmetric interior point is used only for a constructive certificate.
        gap = (sum(q)+recycle-total)/5
        fixed = q-gap
        low, high = intersection([d.span(q.sum(), 1.5),
                                  (all_q[0]-recycle-.5, all_q[1]-recycle+.5)])
        require(abs(gap) <= .5 and all_q[0] <= total+gap <= all_q[1] and low <= fixed.sum() <= high,
                'Recycling bridge')
        close(fixed.sum()+recycle-gap, total+gap)
        boxes = []
        for flows in ([d.span(x, .5) for x in q], [(x, x) for x in fixed]):
            b = np.array([d.joint_bounds(flow, *z[1]) for flow, z in zip(flows, parts, strict=True)])
            require(np.all(b[:, 0] <= b[:, 1]), 'Empty route interval')
            a, h = intersection([C, b.sum(0)])
            require(0 < a < h, 'Incompatible aggregate')
            boxes.append((a, h))
        # First C interval projects each process separately. Ignoring further
        # coupling with the total here widens the outer box, safely for exclusions.
        bounds.append([low, high, *boxes[0], fixed.sum(), *boxes[1]])
        detail.append(dict(month=t, flows=fixed, bands=b, process=parts,
                           center=q.sum(), aggregate=C, reports=len(shown), gap=gap))
    require(sum(x['gap'] != 0 for x in detail) == 1, 'Unexpected flow revision')
    return tuple(np.log(np.array(bounds).T)), detail


def divided(a, b, lo, hi):
    require(0 < lo <= hi, 'Nonpositive denominator')
    return [float(min(a/lo, a/hi)), float(max(b/lo, b/hi))]


def linear(p, lo, hi):
    """Exact range of cov(p, first difference)/sd(p), with shared monthly endpoints."""
    z = (p-p.mean())/np.std(p, ddof=1)/(len(p)-1)
    w = np.r_[-z[0], z[:-1]-z[1:], z[-1]]
    return float(np.minimum(w*lo, w*hi).sum()), float(np.maximum(w*lo, w*hi).sum())


def ratio_box(lower, upper, scale):
    return divided(*o.sd_box(lower, upper), *scale)


def market(box, p, lag):
    yl, yh, kl, kh, y, *_ = box
    scale = o.sd_box(yl, yh)
    k = ratio_box(kl, kh, scale)
    r = ratio_box(yl-kh, yh-kl, scale)
    out = dict(Q_sd=list(scale), K=k, R=r)
    for tag, z in [('now',p), ('lag',lag)]:
        for key, a, b in [('Q', yl, yh), ('K', kl, kh), ('R', yl-kh, yh-kl)]:
            out[tag+'_'+key] = divided(*linear(z, a, b), *scale)
        out['P' if tag == 'now' else 'lag'] = divided(*([np.std(z, ddof=1)]*2), *scale)
    q = np.diff(y)
    a, b = linear(q, kl, kh)
    eps = o.sd_upper(yl-y, yh-y)*k[1]*scale[1]  # Cauchy bound on quantity rounding
    beta = divided(a*np.std(q, ddof=1)-eps, b*np.std(q, ddof=1)+eps, scale[0]**2, scale[1]**2)
    floor = o.corr_floor(beta[0], *k, r[0])
    x = np.clip(np.sqrt(max(0., -beta[1])), *k)
    n = beta[1]/x - x
    out.update(beta_K=beta, offset_K=[floor, float(min(1., max(n/r[0], n/r[1])))])
    return out


def center_matrix(n):
    d = np.diff(np.eye(n), axis=0)
    return d-d.mean(0)


def upper_path(lo, hi):
    """Construct a maximizer of centered first-difference energy over a level box."""
    point = np.column_stack([lo, hi])
    n = len(lo)-1
    value = np.full((2,2), -np.inf)
    np.fill_diagonal(value, 0.)
    back = []
    for a, b in zip(point, point[1:]):
        cost = value[:, :, None] + (a[:, None]-b[None, :])**2
        back.append(cost.argmax(1))
        value = cost.max(1)
    value -= (point[0][:, None]-point[-1][None, :])**2/n
    head, tail = np.unravel_index(value.argmax(), value.shape)
    chosen = [tail]
    for table in reversed(back):
        chosen.append(table[head, chosen[-1]])
    answer = point[np.arange(n+1), chosen[::-1]]
    close(np.std(np.diff(answer), ddof=1), o.sd_upper(lo, hi), 1e-10)
    return answer


def bracket(y, lo, hi, beta, maximize):
    """Seek two paths bracketing beta by varying the coefficient on log output."""
    H = center_matrix(len(lo))
    q = H@y
    def at(t):
        lam = -t if maximize else t
        if maximize:
            c = upper_path(lo-lam*y, hi-lam*y)+lam*y
        else:
            fit = lsq_linear(H, lam*q, bounds=(lo, hi), tol=1e-13, method='bvls')
            require(fit.success, 'Lower path')
            c = fit.x
        return c, float((H@c)@q/(q@q))
    a, b = -8., 8.
    x, low = at(a)
    z, high = at(b)
    if low > beta or high < beta:
        return None, -a if low > beta else -b
    for _ in range(32):
        t = (a+b)/2
        c, reached = at(t)
        if reached <= beta:
            x, low, a = c, reached, t
        else:
            z, high, b = c, reached, t
    point = x if high-low < 1.e-13 else x+(beta-low)/(high-low)*(z-x)
    close((H@point)@q/(q@q), beta, 1e-10)
    return point, -t if maximize else t


def joint(box, k, r):
    # For a simultaneous match, beta = cov(q,k)/var(q) is determined.
    yl, yh, kl, kh, y, lo, hi = box
    beta = (1+k*k-r*r)/2
    H = center_matrix(len(y))
    norm = np.linalg.norm(H@y)
    def energy(c):
        return np.linalg.norm(H@c)/norm
    a, low = bracket(y, lo, hi, beta, False)
    b, high = bracket(y, lo, hi, beta, True)
    if a is not None and b is not None and energy(a) <= k <= energy(b):
        alpha = brentq(lambda u:energy(a+u*(b-a))-k, 0., 1.)
        result = a+alpha*(b-a)
        close(energy(result), k, 1.e-9)
        close(energy(y-result), r, 1.e-9)
        return 'attained', result, None
    # Failure of this construction proves nothing. Use a necessary projection
    # on the OUTER box, valid for any flows in their allowable intervals.
    for lam in (low, high):
        s = kl-np.maximum(lam*yl, lam*yh)
        h = kh-np.minimum(lam*yl, lam*yh)
        left, right = ratio_box(s, h, o.sd_box(yl, yh))
        want = float(np.sqrt(max(0., k*k+lam*lam-2*lam*beta)))
        if want > right+PLAN['certificate_tol'] or want < left-PLAN['certificate_tol']:
            return 'excluded', None, dict(lam=float(lam), implied=want, allowed=[left, right])
    return 'unresolved', None, None


def disaggregate(levels, detail, k, r, tag, idx):
    rows_out, Q, C = [], [], []
    for total, row in zip(np.exp(levels), detail, strict=True):
        lo, hi = row['bands'].T
        a, b = row['aggregate']
        require(a-1.e-6 <= total <= b+1.e-6, 'Shared chart values')
        weight = (total-lo.sum())/(hi-lo).sum()
        capacity = lo+weight*(hi-lo)
        close(capacity.sum(), total, 1.e-6)
        for c, q, (obs_q, (usage, idle, direct)) in zip(capacity, row['flows'], row['process'], strict=True):
            for x, (low, high) in [(q, d.span(obs_q, .5)), (q/c, usage), (c-q, idle), (c, direct)]:
                require(low-1e-6 <= x <= high+1e-6, 'Witness invalid at process level')
        C.append(float(sum(capacity)))
        Q.append(float(sum(row['flows'])))
        item = dict(scenario=tag, id=idx, month=row['month'], status='interval_witness_only')
        for name, qty, supply in zip(PLAN['measured'], row['flows'], capacity, strict=True):
            item[name+'_Q'] = qty
            item[name+'_C'] = supply
        rows_out.append(item)
    sd = np.std(np.diff(np.log(Q)))
    close(np.std(np.diff(np.log(C)))/sd, k, 1.e-9)
    close(np.std(np.diff(np.log(np.array(Q)/C)))/sd, r, 1.e-9)
    return rows_out



def masks():
    n = PLAN['end']-PLAN['first']
    yield 'full', np.ones(n, dtype=bool)
    for j in range(n):
        yield 'drop_'+str(j+1), np.arange(n) != j
    for size in (12, 18, 24):
        for j in range(n-size+1):
            yield f'roll_{size}_{j+1}', (np.arange(n) >= j) & (np.arange(n) < j+size)


def price_clocks(base, source):
    home = base/'第一阶段_产业依据与方程检验'/'研究复核'
    daily = measurement(home, 'daily_local.csv', '计算结果')
    panel = o.routes.setup.po.sp.sc.panel(base)[1:30]
    require([x['month'] for x in panel] == months('2022-12', '2025-04'), 'Quote clock')
    clocks = {}
    for k in pc.SPEC['rules']:
        levels = []
        for row in panel:
            valid = [p for _, p in pc.windows(daily, row['month'], k)]
            if k == 0:
                close(float(np.mean(valid)), float(row['monthly_spot']), 1.e-6)
            levels.append(np.mean(valid)/float(row['cpi']))
        dlog = np.diff(np.log(levels))
        clocks[k] = (dlog[1:], dlog[:-1])
    for x, original in zip(clocks[0], source[-2:], strict=True):
        close(np.max(abs(x-original)), 0., 1.e-10)
    return clocks


def pencils(x):
    """Cov(p,l) - a Var(p) - b Var(k) <= lambda Var(q). 3x3 forms per date mask."""
    a, b = PLAN['weights']
    p, l, q, k = x[:4]
    flags = np.array([m for _, m in masks()], float)
    def multiply(y, z):
        # Sum month-level raw Grams and subtract weight times the two means.
        g = np.einsum('tni,tnj->tij', y, z)
        sy = (flags @ y.reshape(len(y), -1)).reshape(len(flags), -1, 3)
        sz = (flags @ z.reshape(len(z), -1)).reshape(len(flags), -1, 3)
        m = (flags @ g.reshape(len(y), -1)).reshape(len(flags), 3, 3)
        m -= np.einsum('tni,tnj->tij', sy, sz)/flags.sum(1)[:, None, None]
        return .5*(m+m.transpose(0, 2, 1))
    B = multiply(q, q)
    w, v = np.linalg.eigh(B)
    require(np.min(w) > 1.e-15, 'Singular output')
    W = (v/np.sqrt(w[:, None, :])) @ v.transpose(0, 2, 1)
    require(abs(W@B@W-np.eye(3)).max() < 1.e-9, 'Output normalization')
    pr, kk, pl = multiply(p, p), multiply(k, k), multiply(p, l)
    C = pl-a*pr-b*kk
    top = np.linalg.eigvalsh(W@C@W)[:, -1]
    G = top[:, None, None]*B-C
    require(np.min(np.linalg.eigvalsh(G)/np.linalg.norm(B, axis=(1,2))[:, None]) > -1.e-9,
            'Nonpositive slack')
    costs = np.stack([pl[0]-r*pr[0]-s*kk[0] for r, s in GRID])
    sensitivity = np.linalg.eigvalsh(W[0]@costs@W[0])[:, -1]
    close(top[0], sensitivity[GRID.index((a, b))])
    fixed = np.trace(C[0])/np.trace(B[0])
    return top, sensitivity, float(fixed)


def support(box, mask):
    """Output SD bounds and a capacity SD ceiling for the same retained changes."""
    yl, yh, kl, kh, y, *_ = box
    idx = np.flatnonzero(mask)
    if idx[-1]-idx[0]+1 == len(idx):
        sl = slice(idx[0], idx[-1]+2)
        return o.sd_box(yl[sl], yh[sl]), o.sd_upper(kl[sl], kh[sl])
    D = np.diff(np.eye(len(y)), axis=0)[mask]
    H = D-D.mean(0)
    g = H.T@(H@y)/np.linalg.norm(H@y)
    lower = float(np.minimum(g*yl, g*yh).sum()/np.sqrt(len(idx)-1))
    require(lower > 0, 'Quantity scale')
    # Deleting one date reduces the centered sum of squares on every path.
    factor = float(np.sqrt((len(mask)-1)/(len(idx)-1)))
    return (lower, factor*o.sd_upper(yl, yh)), factor*o.sd_upper(kl, kh)


def separation(prices, mask, domain, top, key, a, b, rule):
    p, l = [x[mask] for x in prices]
    sd, high = domain
    var, cross = np.cov(p, l)[0]
    cov = divided(cross, cross, sd[0]**2, sd[1]**2)
    price = divided(var, var, sd[0]**2, sd[1]**2)
    k = float(high/sd[0])
    maximum = float(top+a*price[1]+b*k**2)
    req = float(np.sqrt(max(0., (cov[0]-top-a*price[1])/b))) if b > 0 else None
    return dict(key=key, rule=rule, n=int(mask.sum()), p=a, k=b, ceiling=float(top), cov=cov,
                price_variance=price, capacity_limit=k, max_cov=maximum,
                required_capacity=req, gap=cov[0]-maximum, autocorr=float(np.corrcoef(p,l)[0,1]))


def audit_prices(clocks, box, tests):
    a, b = PLAN['weights']
    ceilings, sweep = [np.asarray(x) for x in zip(*tests, strict=True)]
    top = np.max(ceilings, axis=0)
    checks = []
    for i, (key, mask) in enumerate(masks()):
        domain = support(box, mask)
        if key == 'full':
            grid = [separation(clocks[0], mask, domain, u, key, x, y, 0)
                    for (x, y), u in zip(GRID, sweep.max(0), strict=True)]
        for h in clocks if key == 'full' or key.startswith('drop') else [0, 1]:
            checks.append(separation(clocks[h], mask, domain, top[i], key, a, b, h))
    totals = []
    for prefix in ('full', 'drop_', 'roll_12_', 'roll_18_', 'roll_24_'):
        for group in ([0], [1], list(clocks)):
            subset = [g['gap'] for g in checks if g['key'].startswith(prefix) and g['rule'] in group]
            if len(group) > 2 and prefix.startswith('roll'):
                continue
            totals.append(dict(window=prefix, rules=group, n=len(subset), separate=sum(y>1.e-8 for y in subset),
                               gap=[min(subset), max(subset)]))
    info = dict(full=[g for g in checks if g['key']=='full'], windows=totals,
                attaining_id=int(np.argmax(ceilings[:, 0])), sweep=grid)
    info['all_ceilings'] = ceilings[:, 0].tolist()
    return info, checks

def model(source):
    archive = st.validate(read(st.OUT))
    require(st.portable(read(source/'audit.json')) == archive, 'Wrong construction archive')
    result, design, tests = [], [], []
    for i, r in enumerate(archive['cases']):
        file = source/f'load{i:03}.npy'
        require(digest(file) == r['pulse'] and r['minimum'] > 0 and 'error' not in r, 'Wrong design')
        load = np.load(file, allow_pickle=False)
        old = o.scaled(o.filters(load))
        for a, b in zip(('relative','effective','active','intensity','utilization','total'),
                        ('P','K','U','load','R','now_Q'), strict=True):
            close(r['window'][a], old[b], 1.e-10)
        for x, key in zip(r['window']['split'], ('now_K','now_U','now_load'), strict=True):
            close(x, old[key], 1.e-10)
        x = o.filters(load, PLAN['first'], PLAN['end'])
        v = o.scaled(x)
        top, sensitivity, fixed = pencils(x)
        tests.append((top, sensitivity))
        v['sign_sd_Q_cap'] = float((v['peak_Q']+2*PLAN['end']*1.e-12)*np.sqrt(x.shape[1]/(x.shape[1]-1)))
        v['sign_sd_P_cap'] = float((v['peak_P']+2*PLAN['end']*1.e-12)*np.sqrt(x.shape[1]/(x.shape[1]-1)))
        v['autocov_limit'] = float(top[0])
        v['autocov_fixed'] = fixed
        require(fixed <= top[0]+1.e-10, 'Fixed score')
        for t in ('now_', 'lag_'):
            close(v[t+'Q'], v[t+'K']+v[t+'R'], 1.e-10)
            close(v[t+'R'], v[t+'U']+v[t+'load'], 1.e-10)
        close(v['beta_K'], (1+v['K']**2-v['R']**2)/2, 1.e-10)
        close(v['offset_K'], (v['beta_K']-v['K']**2)/(v['K']*v['R']), 1.e-10)
        center = (x-x.mean(1, keepdims=True)).reshape(len(x), -1, 3)
        ceiling = o.ceilings(center)
        for name in ('diag_price_max', 'K', 'diag_K', 'fixed_K'):
            v['bound_'+name] = ceiling[name]
        score = np.array([v['P']*v['now_Q'], v['lag']*v['lag_Q'], v['P']**2]) @ o.PLAN['test_weights']
        close(v['bound_fixed_K'], score-v['K']**2, 1.e-10)
        require(v['bound_diag_price_max'] >= v['P']-1.e-10, 'Diagonal bound')
        design.append(dict(id=i, **r['case'], failed=r['raw']['failed']))
        result.append(v)
    return result, design, tests


def score_floor(b):
    require(o.PLAN['test_weights'] == [5., -4.5, .5] and b['now_Q'][0] > 0 and b['lag_Q'][0] > 0,
            'Price weight directions')
    return float(5*b['now_Q'][0]*b['P'][0] - 4.5*b['lag_Q'][1]*b['lag'][1] + .5*b['P'][0]**2-b['K'][1]**2)


def signed(v):
    return v['now_Q'] > 0 and v['lag_Q'] > 0


def panel(result, design, idx):
    choose = [result[i] for i in idx]
    require(choose, 'Empty comparator')
    h = lambda key: sum(v[key] > 0 for v in choose)
    return dict(n=len(idx), positive=h('now_Q'), lag_positive=h('lag_Q'),
                both=sum(map(signed, choose)), raw_fail=sum(design[i]['failed'] for i in idx),
                bounds=o.ranges(choose))


def scenario(source, result, pixels, pt, panels, logs, proof):
    box, detail = ledger(source, pixels, pt)
    tag = f'px{pixels}_pt{pt:.2f}'
    for j, row in enumerate(detail):
        panels.append(dict(tag=tag, month=row['month'], reports=row['reports'],
                           **dict(zip(('Qmin','Qmax','Cmin','Cmax','Qfixed','Cfixed_min','Cfixed_max'),
                                      np.exp(np.array(box)[:, j]), strict=True))))
    target = market(box, *source[-2:])
    floor = score_floor(target)
    match = {key: [] for key in target}
    marginal, attained, excluded, unresolved = [], [], [], []
    for i, v in enumerate(result):
        flags = {}
        for key, (lo, hi) in target.items():
            value = v['sd_Q' if key == 'Q_sd' else key]
            flags[key] = lo-1.e-10 <= value <= hi+1.e-10
            if flags[key]:
                match[key].append(i)
        label = 'outside_sign_or_marginal'
        if signed(v) and flags['K'] and flags['R']:
            marginal.append(i)
            label, candidate, cut = joint(box, v['K'], v['R'])
            if label == 'attained':
                proof.extend(disaggregate(candidate, detail, v['K'], v['R'], tag, i))
                attained.append(i)
            elif label == 'excluded':
                excluded.append(dict(id=i, **cut))
            else:
                unresolved.append(i)
        logs.append(dict(scenario=tag, id=i, both=signed(v), **flags, joint=label))
    count = lambda ids: {name: len(set(values) & set(ids)) for name, values in match.items()}
    return dict(px=pixels, pt=pt, target=target, score_floor=floor,
                counts=count(range(len(result))), positive_counts=count([i for i, v in enumerate(result) if signed(v)]),
                marginal=marginal, attained=attained, excluded=excluded, unresolved=unresolved,
                attained_counts=count(attained), reached=o.ranges([result[i] for i in attained]) if attained else {},
                diag_price_at_least=sum(v['bound_diag_price_max'] >= target['P'][0] for v in result),
                psd_score_at_least=sum(v['bound_K'] >= floor for v in result))


def validate(v):
    check_hashes(v, FILES)
    require(v['plan'] == PLAN and v['all']['n'] == 288 and
            v['signed']['n'] == v['all']['both'] and len(v['by_project']) == 4, 'Design archive')
    for key in ('positive', 'lag_positive', 'both', 'n', 'raw_fail'):
        require(v['all'][key] == sum(s[key] for s in v['by_project'].values()), 'Counting by cost')
    slots = {(x, y) for x in PLAN['chart_pixels'] for y in PLAN['chart_points']}
    require(len(v['scenarios']) == len(slots), 'Incomplete sensitivity')
    for case in v['scenarios']:
        slots.remove((case['px'], case['pt']))
        close(case['score_floor'], score_floor(case['target']))
        ids = [x['id'] for x in case['excluded']] + case['attained'] + case['unresolved']
        require(sorted(set(ids)) == case['marginal'] and len(ids) == len(case['marginal']), 'Joint partition')
        require(sum(case['attained_by_project'].values()) == len(case['attained']), 'Joint count')
        for cut in case['excluded']:
            lo, hi = cut['allowed']
            require(cut['implied'] < lo-1.e-8 or cut['implied'] > hi+1.e-8, 'Weak certificate')
        for key, (lo, hi) in case['target'].items():
            require(lo <= hi and case['counts'][key] >= case['positive_counts'][key] >=
                    case['attained_counts'][key], 'Invalid interval counts')
        for key in ('K', 'R', 'beta_K', 'offset_K'):
            require(case['attained_counts'][key] == len(case['attained']), 'Inconsistent witness')
    s = v['restriction']
    require([r['rule'] for r in s['full']] == pc.SPEC['rules'] and
            [(r['p'],r['k']) for r in s['sweep']] == GRID, 'Price screen')
    for r in s['sweep'] + s['full']:
        close(r['max_cov'], r['ceiling']+r['p']*r['price_variance'][1]+r['k']*r['capacity_limit']**2)
        close(r['gap'], r['cov'][0]-r['max_cov'])
    require(len(s['all_ceilings']) == v['all']['n'] and
            s['attaining_id'] == int(np.argmax(s['all_ceilings'])), 'Incomplete pencil bound')
    close(v['all']['bounds']['autocov_limit'][1], s['full'][0]['ceiling'])
    close(max(s['all_ceilings']), s['full'][0]['ceiling'])
    return v


def run(base, source, records, out):
    out = private_directory(out)
    sig = fingerprints(FILES)
    market_data = inputs(base, records)
    result, design, tests = model(source)
    box, _ = ledger(market_data, 5, .50)
    prices, diagnostics = audit_prices(price_clocks(base, market_data), box, tests)
    folders = {str(g): panel(result, design, [d['id'] for d in design if d['project'] == g])
               for g in st.PLAN['changes']}
    all_scores = panel(result, design, range(len(result)))
    good = panel(result, design, [i for i, v in enumerate(result) if signed(v)])
    panels, logs, proof = [], [], []
    cases = [scenario(market_data, result, px, pt, panels, logs, proof)
             for px in PLAN['chart_pixels'] for pt in PLAN['chart_points']]
    for case in cases:
        case['attained_by_project'] = {
            str(g): sum(design[i]['project'] == g for i in case['attained']) for g in st.PLAN['changes']}
    review = validate(dict(plan=PLAN, sha256_lf=sig, all=all_scores, signed=good,
                           by_project=folders, scenarios=cases, restriction=prices))
    combined = [dict(id=a['id'], **{'case_'+k: val for k, val in a.items() if k != 'id'}, **b)
                for a, b in zip(design, result, strict=True)]
    return finish(out, review, {'diagnostics.csv': diagnostics, 'designs.csv': combined, 'boxes.csv': panels,
                                'screen.csv': logs, 'witness.csv': proof})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'source', 'records', 'out'):
        cli.add_argument('--'+key, required=True, type=Path)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    review = run(args.base, args.source, args.records, args.out)
    if args.publish:
        write_json(OUT, review)
    print(review['all']['n'], review['all']['both'])
    for s in review['scenarios']:
        print(s['px'], s['pt'], len(s['marginal']), len(s['attained']), len(s['excluded']), s['unresolved'])
