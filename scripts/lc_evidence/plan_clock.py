"""Within-month quote rules and analytical smoothing bounds on a fixed plan sample."""
import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from . import schedule_split as ss
from .record import (VERIFY, check_hashes, close, doc, finish, fingerprints, mapped, measurement,
                     months, private_directory, read, require, write_json)

db = ss.db
OUT = VERIFY/'lc_evidence_plan_clock_20261220.json'
FILES = list(dict.fromkeys([*db.FILES, db.OUT, *ss.FILES, ss.OUT, doc('measurement'),
                            Path(__file__).resolve()]))
SPEC = dict(calendar=['2022-10', '2025-03'], window=['2022-12', '2025-03'],
            rules=[0, *range(1, 16), -7, -14], models=['B9', 'R26'], horizons=[2, 3, 6, 12],
            seed=202612200479, histories=32768, start=35, end=63,
            meaning='0: all reported quotes, k: last k reported, -k: last k calendar days. '
                    'Recorded domestic battery grade spot divided by same-month CPI. Compute each '
                    'log difference before any sample omission. Same 28 growth and plan vintages. '
                    'Scores in order: total, published plan, output minus published plan. '
                    'Exploratory ex post measurement comparisons; no vintage-time forecasts.')


def windows(data, key, k):
    eligible = [(r['date'], float(r['P'])) for r in data if r['date'][:7] == key and r['P']]
    require([d for d, _ in eligible] == sorted({d for d, _ in eligible}), 'Dates')
    if k < 0:
        end = monthrange(*map(int, key.split('-')))[1]
        eligible = [(d, p) for d, p in eligible if int(d[-2:]) > end+k]
    elif k:
        require(len(eligible) >= k, 'Too few observed quotes')
        eligible = eligible[-k:]
    require(eligible and all(p > 0 and np.isfinite(p) for _, p in eligible), 'Empty or invalid window')
    return eligible


def center(x):
    return x-x.mean(axis=0)


def mix_guard(logs, q, low, high):
    """Bound normalized scores over every fixed nonnegative blend of clock levels.

    low/high are per-month values of a component of output growth. Demeaning and
    differencing are applied to log prices. The component box includes all joint
    paths, even if rounding choices in different reports are linked.
    """
    n = len(q)
    require(logs.shape[0] == n+1 and np.all(low <= high), 'Quote and outcome dates')
    operator = center(np.diff(np.eye(n+1), axis=0))
    X = operator@logs
    norm = np.linalg.norm
    q_len = norm(center(q))
    columns = np.minimum(X*low[:, None], X*high[:, None]).sum(axis=0)
    # The log-arithmetic minus log-geometric gap lies in [0, range^2/8].
    error = np.ptp(logs, axis=1)**2/8
    coefficients = np.minimum(operator.T*low, operator.T*high).sum(axis=1)
    correction = np.minimum(0., coefficients)@error
    unit = X[:, 0]/norm(X[:, 0])
    floor, ceiling = np.min(unit@X), np.max(norm(X, axis=0))

    def lower(raw, wiggle):
        require(floor > wiggle and q_len > 0, 'Cannot certify price norm')
        return float(raw/(q_len*(ceiling+wiggle if raw >= 0 else floor-wiggle)))

    return dict(log_mix=lower(min(columns), 0.),
                level_mix=lower(min(columns)+correction, 2*norm(error)))


def observed(sample, x):
    q, plan, err, rev = [ss.col(sample, k) for k in ('book', 'plan', 'miss', 'version')]
    num = np.stack([q, plan, q-plan, err, rev], axis=1)
    require(max(abs(num[:, 2]-err-rev)) < 1e-12, 'Plan components')

    def calc(mask):
        price, y = center(x[mask]), center(num[mask])
        return (price@y)/(np.linalg.norm(price)*np.linalg.norm(y[:, 0]))

    full = calc(np.ones(len(x), dtype=bool))
    leave = np.array([calc(mask) for mask in ~np.eye(len(x), dtype=bool)])
    close(full[0], np.corrcoef(q, x)[0, 1])
    close(full[0], full[1]+full[2])
    close(full[2], full[3]+full[4])
    agree = x[:, None]*num[:, :3]
    return dict(score=full[:3].tolist(), first_gap=float(full[3]), vintage=float(full[4]),
                same=(agree > 0).sum(axis=0).tolist(), zero=(agree == 0).sum(axis=0).tolist(),
                leave=[leave[:, :3].min(axis=0).tolist(), leave[:, :3].max(axis=0).tolist()])


def market(base, table):
    sample = [r for r in ss.panel(base)[0] if 'plan' in r]
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    daily = measurement(home, 'daily_local.csv', '计算结果')
    book = mapped(measurement(home, 'months_local.csv', '计算结果'), 'month')
    dates = months(*SPEC['calendar'])
    require([r['month'] for r in sample] == dates[2:] == months(*SPEC['window']), 'Plan months')
    issues = mapped(sample, 'month')
    results, prices = [], []
    for k in SPEC['rules']:
        series, counts, before, after = [], [], 0, 0
        for m in dates:
            quotes = windows(daily, m, k)
            avg = float(np.mean([p for _, p in quotes]))
            if k == 0:
                close(avg, float(book[m]['P']), 1e-5)
                require(int(book[m]['P_n']) == len(quotes), 'Mean count')
            price = avg/float(book[m]['cpi'])
            counts.append(len(quotes))
            series.append(np.log(price))
            row = issues.get(m)
            first, last = quotes[0][0], quotes[-1][0]
            if row:
                before += int(last < row['issue'][:10])
                after += int(first > row['issue'][:10])
            table.append(dict(month=m, rule=k, first=first, last=last, days=len(quotes), price=price,
                              issue=row['issue'] if row else None, growth=row['book'] if row else None,
                              planned=row['plan'] if row else None))
        prices.append(series)
        x = np.diff(series)
        if k == 0:
            for seq, key in ((x[1:], 'price'), (x[:-1], 'lag_price')):
                require(max(abs(seq-ss.col(sample, key))) < 1e-10, 'Deflator or month mismatch')
        results.append(dict(clock=k, min_quotes=min(counts), max_quotes=max(counts), quotes=sum(counts),
                            before=before, after=after, now=observed(sample, x[1:]), lag=observed(sample, x[:-1])))
    q, plan, lo, hi = [ss.col(sample, name) for name in ('book', 'plan', 'low', 'high')]
    initial = plan+ss.col(sample, 'miss')
    ymin, ymax = ss.col(sample, 'ylo'), ss.col(sample, 'yhi')
    guards = {}
    log_prices = np.asarray(prices).T
    for when, col in (('now', log_prices[1:]), ('lag', log_prices[:-1])):
        bounds = [(q, q), (plan, plan), (q-plan, q-plan), (lo, hi), (q-hi, q-lo),
                  (initial-plan, initial-plan), (ymin-hi, ymax-lo)]
        guards[when] = [mix_guard(col, q, a, b) for a, b in bounds]
    return dict(records=len(sample), rules=results, guards=guards,
                guard_order=['total', 'plan', 'residual', 'plan_range', 'residual_range',
                             'first_gap', 'first_gap_range'])


def impulse_rows(ir, delay, variable):
    """Reconstruct the 28 x 63 x 4 lower triangular exposure directly."""
    lo, end = SPEC['start'], SPEC['end']
    require(0 <= delay <= lo, 'Lag')
    data = np.zeros((end-lo, end, 4))
    for i in range(lo, end):
        data[i-lo, :i-delay+1, :] = ir[:i-delay+1, :, variable][::-1]
    return data.reshape(end-lo, -1)


def model_inputs(ir):
    require(ir.shape == (69, 4, 7) and np.all(np.isfinite(ir)), 'Response width')
    prices = [impulse_rows(ir, lag, 0) for lag in range(max(SPEC['horizons'])+3)]
    previous = impulse_rows(ir, 1, 1)
    output = impulse_rows(ir, 0, 1)-previous
    prior_plan = impulse_rows(ir, 1, 3)-previous
    impact = np.zeros_like(output)
    for i, t in enumerate(range(SPEC['start'], SPEC['end'])):
        impact[i, t*4:t*4+4] = ir[0, :, 1]
    error = float(np.max(abs(output-prior_plan-impact)))
    require(error < 1e-10 and np.max(abs(ir[:, 3])) < 1e-10, 'Order date or collateral loading')
    # Keep all four columns in both the exact product and stochastic replay.
    differences = np.stack([now-lag for now, lag in zip(prices[:-1], prices[1:], strict=True)])
    return differences, [output, prior_plan, impact], error


def intervals(x, other, scores):
    """Vectors in rows, output components in the middle dimension. All weights in [0,1]."""
    dx = other-x
    c = (x*x).sum(axis=1, keepdims=True)
    d = (dx*x).sum(axis=1, keepdims=True)
    e = (dx*dx).sum(axis=1, keepdims=True)
    w0 = np.clip(-d/np.where(e == 0, 1., e), 0., 1.)
    require(np.min(c+2*d*w0+e*w0**2) > 1e-20, 'Undefined price norm')
    A = np.einsum('ni,nji->nj', x, scores)
    B = np.einsum('ni,nji->nj', dx, scores)
    den = B*d-A*e
    turning = np.clip((A*d-B*c)/np.where(den == 0, 1., den), 0., 1.)
    weights = np.stack((np.zeros_like(A), turning, np.ones_like(A)))
    def value(w):
        return (A+B*w)/np.sqrt(c+2*d*w+e*w*w)
    v = value(weights)
    best = np.take_along_axis(weights, np.argmax(v, axis=0)[None], axis=0)[0]
    return v.min(axis=0), v.max(axis=0), best, value


def joint(value, best, target):
    """Superlevel sets of each component with a positive target are intervals."""
    require(np.min(target) > 0, 'Positive targets only')
    good = (value(best) >= target).all(axis=1)
    bounds = []
    for edge in (0., 1.):
        inside, outside = best.copy(), np.full_like(best, edge)
        done = value(outside) >= target
        for _ in range(44):
            mid = (inside+outside)/2
            ok = value(mid) >= target
            inside, outside = np.where(ok, mid, inside), np.where(ok, outside, mid)
        bounds.append(np.where(done, edge, inside))
    lo, hi = bounds[0].max(axis=1), bounds[1].min(axis=1)
    require(not np.any(good & (lo > hi) & (lo-hi < 1e-10)), 'Indeterminate joint threshold')
    success = good & (lo <= hi)
    witness = (lo+hi)/2
    require(np.all(value(witness[:, None])[success] >= target-1e-10), 'Invalid common weight')
    return success, witness


def cone(X, y):
    """Positive score support for arbitrary fixed lag weights, with a dual bound."""
    weights, _ = nnls(X, y)
    proj = X@weights
    mag = np.linalg.norm(proj)
    require(mag > 1e-12 and min(weights) >= 0., 'No positive projection')
    mix = weights/sum(weights)
    direction = X@mix
    attained = float((direction@y)/np.linalg.norm(direction))
    # For any convex combination u, ||Xu|| >= sigma_min(X)/sqrt(number of columns).
    slack = max(0., float(max(X.T@(y-proj))))
    floor = np.linalg.svd(X, compute_uv=False)[-1]/np.sqrt(X.shape[1])
    require(floor > 0, 'Singular lag basis')
    upper = float(mag+slack/floor)
    close(upper, attained, 1e-9)
    return dict(attained=attained, upper=upper, weights=mix.tolist())


def integrated(price, terms, lag):
    length = max(SPEC['horizons'])+1
    X = np.column_stack([center(t).ravel() for t in price[lag:lag+length]])
    y = np.stack([center(t).ravel() for t in terms])
    y /= np.linalg.norm(y[0])
    lower, upper, best, value = intervals(X[:, 0][None], X[:, 1][None], y[None])
    endpoints = [value(np.array([[t]]))[0].tolist() for t in (0, 1)]
    return dict(ends=endpoints, lower=lower[0].tolist(), upper=upper[0].tolist(),
                argmax=best[0].tolist(),
                long=[dict(lag=h, components=[cone(X[:, :h+1], t) for t in y])
                      for h in SPEC['horizons']])


def replay(tag, price, terms, draws, threshold, table):
    high, wins = [], []
    for block in np.array_split(draws, 32):
        x, other, q, b, u = [center(t@block.T).T for t in [*price[:2], *terms]]
        close(np.max(abs(q-b-u)), 0., 1e-8)
        targets = np.stack([q, b, u], axis=1)/np.linalg.norm(q, axis=1)[:, None, None]
        _, maxima, best, at = intervals(x, other, targets)
        ok, weight = joint(at, best, threshold)
        high.append(maxima)
        wins.append(ok)
        for score, enough, w in zip(maxima, ok, weight, strict=True):
            table.append(dict(tag=tag, path=len(table) % len(draws), total=score[0],
                              plan=score[1], residual=score[2], possible=bool(enough),
                              common_weight=float(w) if enough else None))
    high, wins = np.vstack(high), np.concatenate(wins)
    return dict(n=len(high), thresholds=threshold.tolist(), attainable=(high >= threshold).sum(0).tolist(),
                jointly=int(sum(wins)), quantiles=np.quantile(high, [.025, .5, .975], axis=0).tolist())


def validate(v):
    check_hashes(v, FILES)
    empirical = ss.validate(read(ss.OUT))['panels']['all']
    ref = db.validate(read(db.OUT))
    m = v['market']
    require(v['spec'] == SPEC and m['records'] == SPEC['end']-SPEC['start'] and
            [r['clock'] for r in m['rules']] == SPEC['rules'], 'Market window')
    for when, key in (('now', 'price'), ('lag', 'lag_price')):
        prior = empirical[key]
        vals = prior['scores']
        mean = m['rules'][0][when]['score']
        for a, b in zip(mean, [prior['total'], vals['plan'], vals['miss']+vals['version']], strict=True):
            close(a, b, 1e-10)
        lower = m['guards'][when]
        require(len(lower) == len(m['guard_order']) == 7 and lower[3]['level_mix'] <= lower[1]['level_mix']+1e-10
                and lower[4]['level_mix'] <= lower[2]['level_mix']+1e-10 and
                lower[6]['level_mix'] <= lower[5]['level_mix']+1e-10, 'Publication bounds')
        for r in m['rules']:
            u = r[when]
            require(lower[5]['level_mix'] <= u['first_gap']+1e-10, 'First print')
            total, plan, surprise = u['score']
            close(total, plan+surprise)
            close(surprise, u['first_gap']+u['vintage'])
            require(all(lower[k]['level_mix'] <= lower[k]['log_mix']+1e-10 and
                        lower[k]['log_mix'] <= value+1e-10 for k, value in enumerate(u['score'])),
                    'Rule envelope')
            require(all(s+z <= m['records'] for s, z in zip(u['same'], u['zero'], strict=True)),
                    'Sign count')
    for row, tag in zip(v['models'], SPEC['models'], strict=True):
        t = next(y for y in ref['cases'] if y['tag'] == tag)
        require(row['tag'] == tag and row['floor'] == t['floor'] and row['floor'] > 0 and
                row['raw_failed'] == t['raw_failed'] and row['dating_error'] < 1e-10, 'Branches')
        for when in ('now', 'lag'):
            z = row[when]
            for end in z['ends']:
                close(end[0], end[1]+end[2])
            for j in range(3):
                low, high = z['lower'][j], z['upper'][j]
                require(all(low <= r[j]+1e-10 and high >= r[j]-1e-10 for r in z['ends']) and
                        0 <= z['argmax'][j] <= 1, 'Endpoint bounds')
                for r, h in zip(z['long'], SPEC['horizons'], strict=True):
                    k = r['components'][j]
                    close(sum(k['weights']), 1.)
                    close(k['attained'], k['upper'], 1e-9)
                    require(r['lag'] == h and len(k['weights']) == h+1 and min(k['weights']) >= 0 and
                            k['upper'] >= high-1e-9, 'Lag support')
                    high = k['upper']
        for a, b in zip(row['now']['ends'][1], row['lag']['ends'][0], strict=True):
            close(a, b)
        sim = row['replay']
        require(sim['n'] == SPEC['histories'] and 0 <= sim['jointly'] <= min(sim['attainable'])
                and max(sim['attainable']) <= sim['n'] and sim['thresholds'] ==
                [r['level_mix'] for r in m['guards']['now'][:3]], 'Sample check')
    return v


def run(base, out):
    ref = db.validate(read(db.OUT))
    table, histories, selected = [], [], {}
    observed_data = market(base, table)
    gate = np.array([t['level_mix'] for t in observed_data['guards']['now'][:3]])
    rng = np.random.default_rng(SPEC['seed'])
    ids = rng.integers(16, size=(SPEC['histories'], SPEC['end']), dtype=np.int8)
    support = db.rg.rv.Reserved(**db.rg.SCOPE['chosen']).eps
    require(support.shape == (16, 4) and len(np.unique(support, axis=0)) == 16
            and np.all(abs(support) == 1), 'Original shock support')
    draws = support[ids].reshape(len(ids), -1)
    for tag, _, ir in db.load(base, read(db.bg.OUT), read(db.rg.OUT)):
        if tag not in SPEC['models']:
            continue
        info = next(c for c in ref['cases'] if c['tag'] == tag)
        price, terms, gap = model_inputs(ir)
        selected[tag] = dict(tag=tag, floor=info['floor'], raw_failed=info['raw_failed'],
                             dating_error=gap, now=integrated(price, terms, 0), lag=integrated(price, terms, 1),
                             replay=replay(tag, price, terms, draws, gate, histories))
    v = validate(dict(spec=SPEC, sha256_lf=fingerprints(FILES), market=observed_data,
                      models=[selected[tag] for tag in SPEC['models']]))
    return finish(private_directory(out), v, {'quotes.csv': table, 'histories.csv': histories})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base', type=Path)
    cli.add_argument('--out', type=Path)
    cli.add_argument('--publish', action='store_true')
    opt = cli.parse_args()
    if opt.base or opt.out:
        require(opt.base and opt.out, 'Both paths required')
        report = run(opt.base, opt.out)
        if opt.publish:
            write_json(OUT, report)
    else:
        require(not opt.publish, 'Recompute before publishing')
        report = validate(read(OUT))
    print(report['market']['guards']['now'])
    for result in report['models']:
        print(result['tag'], result['now']['upper'], result['replay']['jointly'])
