"""Route contributions on the 54e/64c dates, before and after calendar-day normalization."""
import argparse
from calendar import monthrange
from pathlib import Path

import numpy as np

from . import price_overlap as overlap
from .record import (VERIFY, check_hashes, close, fingerprints, finish, months,
                     private_directory, read, require, write_json)

OUT = VERIFY/'lc_evidence_route_calendar_20261220.json'
FILES = [*overlap.FILES, overlap.OUT, Path(__file__).resolve()]
ROUTES = ('sc', 'mica', 'salt')
VOLUMES = ('monthly', 'daily')
CLOCKS = ('now', 'lag')
PLAN = dict(routes=list(ROUTES), quantity=['2023-01', '2025-04'], changes=overlap.PLAN['changes'],
            prices=overlap.PLAN['prices'], calendar='Gregorian days including weekends',
            leave='All 27 single-row omissions, after forming original changes and lags.',
            omit_end_months=[1, 2, 3], top_signed=3,
            note='Printed three-process flows, excluding recycling. Each split uses the total '
                 'quantity standard deviation for its own calendar convention. Descriptive only.')
TOL = 1.e-11


def calendar_days(dates):
    require(dates and dates == months(dates[0], dates[-1]), 'Nonconsecutive calendar')
    return np.array([monthrange(*map(int, t.split('-')))[1] for t in dates])


def split(levels):
    """Divide each route's increment by the logarithmic mean of the two total levels."""
    x = np.asarray(levels, float)
    require(x.ndim == 2 and x.shape[1] == len(ROUTES) and len(x) >= 2
            and np.isfinite(x).all() and x.min() > 0, 'Invalid production levels')
    total = x.sum(1)
    rate = np.diff(total)/total[:-1]
    # log1p avoids cancellation. The reciprocal mean is 1/previous at equal totals.
    inv = np.divide(np.log1p(rate), rate, out=np.ones_like(rate), where=rate != 0)/total[:-1]
    parts = np.diff(x, axis=0)*inv[:, None]
    q = np.diff(np.log(total))
    require(np.max(abs(parts.sum(1)-q)) < TOL, 'Route bridge')
    return q, parts


def measures(levels, days):
    x = np.asarray(levels, float)
    d = np.asarray(days, float)
    require(d.shape == (len(x),) and np.isfinite(d).all() and d.min() > 0, 'Calendar days')
    monthly = split(x)
    daily = split(x/d[:, None])
    change = np.diff(np.log(d))
    require(np.max(abs(monthly[0]-daily[0]-change)) < TOL, 'Day bridge')
    return dict(monthly=monthly, daily=daily, duration=change)


def contribution(price, q, parts):
    p, q, x = (np.asarray(a, float) for a in (price, q, parts))
    require(p.shape == q.shape == (len(q),) and x.shape == (len(q), len(ROUTES))
            and np.ptp(p) > 0 and np.ptp(q) > 0 and np.max(abs(x.sum(1)-q)) < TOL, 'Aligned growth')
    a, b, y = p-p.mean(), q-q.mean(), x-x.mean(0)
    den = np.linalg.norm(a)*np.linalg.norm(b)
    cells = a[:, None]*y/den
    effects = cells.sum(0)
    # Independent calculation from all unordered observation pairs, without taking means.
    i, j = np.triu_indices(len(q), 1)
    u, v = p[i]-p[j], q[i]-q[j]
    check = u @ (x[i]-x[j])/(np.linalg.norm(u)*np.linalg.norm(v))
    require(np.max(abs(check-effects)) < TOL, 'Pairwise covariance')
    total = float(a @ b/den)
    close(total, sum(effects), TOL)
    return dict(total=total, **dict(zip(ROUTES, effects.tolist(), strict=True))), cells


def sample(data, prices, keep):
    """Apply the mask to completed observations only. Never connect months across a gap."""
    keep = np.asarray(keep)
    require(keep.dtype == bool and keep.shape == data['duration'].shape and keep.sum() >= 2,
            'Observation mask')
    report, detail = dict(n=int(keep.sum())), {}
    for key in VOLUMES:
        q, parts = (s[keep] for s in data[key])
        report[key] = dict(sd=float(np.std(q, ddof=1)))
        detail[key] = {}
        for clock, price in zip(CLOCKS, prices, strict=True):
            summary, cells = contribution(price[keep], q, parts)
            report[key][clock] = summary
            detail[key][clock] = cells
    # On the monthly denominator, corr(p,q_m) = sd(q_d)/sd(q_m)*corr(p,q_d) + calendar.
    ratio = report['daily']['sd']/report['monthly']['sd']
    effect = dict(scale=ratio)
    days = data['duration'][keep]
    for clock, price in zip(CLOCKS, prices, strict=True):
        p = price[keep]
        raw = float(np.cov(p, days)[0, 1]/(np.std(p, ddof=1)*report['monthly']['sd']))
        monthly, daily = (report[v][clock]['total'] for v in VOLUMES)
        effect[clock] = dict(calendar=raw, rescaling=(1-ratio)*daily, difference=daily-monthly)
        close(monthly, daily*ratio+raw, TOL)
    report['bridge'] = effect
    return report, detail


def full_window(data, prices, dates):
    """Top months are selected by signed centered contribution, not by removal effect."""
    report, detail = sample(data, prices, np.ones(len(dates), bool))
    result, rows = {}, []
    for key in VOLUMES:
        result[key] = {}
        for clock in CLOCKS:
            x = detail[key][clock]
            terms = x.sum(1)
            order = np.argsort(-terms, kind='stable')[:PLAN['top_signed']]
            result[key][clock] = dict(months=[dates[i] for i in order], sum=float(terms[order].sum()),
                                      positive=int(sum(terms > 0)))
            rows.extend(dict(volume=key, clock=clock, month=t, total=float(terms[i]),
                             **dict(zip(ROUTES, x[i].tolist(), strict=True))) for i, t in enumerate(dates))
    return report, result, rows


def leave_one(data, prices, dates):
    rows, summaries = [], {}
    for t, month in enumerate(dates):
        selected, _ = sample(data, prices, np.arange(len(dates)) != t)
        for v in VOLUMES:
            for clock in CLOCKS:
                rows.append(dict(omitted=month, volume=v, clock=clock, **selected[v][clock]))
    for v in VOLUMES:
        summaries[v] = {}
        for clock in CLOCKS:
            z = [r for r in rows if r['volume'] == v and r['clock'] == clock]
            scores = {}
            for label in ('total', *ROUTES):
                a = np.array([r[label] for r in z])
                scores[label] = dict(low=float(a.min()), high=float(a.max()), positive=int(sum(a > 0)),
                                     low_omit=dates[a.argmin()], high_omit=dates[a.argmax()])
            summaries[v][clock] = scores
    return summaries, rows


def compare(levels, dates, clocks):
    require(dates == months(*PLAN['quantity']) and dates[1:] == months(*PLAN['changes'])
            and len(levels) == len(dates) and list(clocks) == list(PLAN['prices']), '54e dates')
    data = measures(levels, calendar_days(dates))
    end = dates[1:]
    keep = np.array([int(m[-2:]) not in PLAN['omit_end_months'] for m in end])
    cases, flow, omissions = {}, [], []
    for name, prices in clocks.items():
        p, lag = prices
        require(p.shape == lag.shape == (len(end),) and np.isfinite([p, lag]).all()
                and np.array_equal(p[:-1], lag[1:]), 'Price alignment')
        full, top, detail = full_window(data, prices, end)
        fixed, _ = sample(data, prices, keep)
        loo, table = leave_one(data, prices, end)
        cases[name] = dict(full=full, outside_q1=fixed, top=top, leave=loo)
        flow.extend(dict(price=name, **x) for x in detail)
        omissions.extend(dict(price=name, **x) for x in table)
    return cases, {'contributions.csv': flow, 'delete_one.csv': omissions}


def check_sample(r, n):
    require(r['n'] == n and min(r[v]['sd'] for v in VOLUMES) > 0, 'Coverage')
    ratio = r['bridge']['scale']
    close(ratio, r['daily']['sd']/r['monthly']['sd'], TOL)
    for clock in CLOCKS:
        for volume in VOLUMES:
            a = r[volume][clock]
            require(abs(a['total']) <= 1+TOL, 'Correlation')
            close(a['total'], sum(a[g] for g in ROUTES), TOL)
        m, d = (r[v][clock]['total'] for v in VOLUMES)
        b = r['bridge'][clock]
        close(b['calendar'], m-ratio*d, TOL)
        close(b['rescaling'], (1-ratio)*d, TOL)
        close(b['difference'], d-m, TOL)


def validate(result):
    check_hashes(result, FILES)
    earlier = overlap.validate(read(overlap.OUT))
    cases = result['cases']
    dates = months(*PLAN['changes'])
    require(result['plan'] == PLAN and list(cases) == list(PLAN['prices']), 'Design')
    for name, case in cases.items():
        old = earlier['clocks'][name]
        check_sample(case['full'], 27)
        check_sample(case['outside_q1'], 19)
        close(case['full']['monthly']['sd'], old['sd_q'], TOL)
        for clock in CLOCKS:
            close(case['full']['monthly'][clock]['total'], old[clock]['corr'], TOL)
            for v in VOLUMES:
                top = case['top'][v][clock]
                require(len(top['months']) == len(set(top['months'])) == PLAN['top_signed']
                        and set(top['months']) <= set(dates) and 0 <= top['positive'] <= 27
                        and np.isfinite(top['sum']), 'Concentration')
                for key in ('total', *ROUTES):
                    s = case['leave'][v][clock][key]
                    require(s['low_omit'] in dates and s['high_omit'] in dates and
                            s['low'] <= s['high'] and 0 <= s['positive'] <= 27 and
                            (s['low'] > 0) == (s['positive'] == 27) and
                            (s['high'] > 0) == (s['positive'] > 0), 'Leave-one range')
            for k in ('low', 'high', 'positive'):
                close(case['leave']['monthly'][clock]['total'][k], old['delete_one'][clock][k], TOL)
    return result


def run(base, e, out):
    sig = fingerprints(FILES)
    quotes, previous, cpi, q, original = overlap.observations(base, e)
    home = base/'第一阶段_产业依据与方程检验'/'研究复核'
    cap = overlap.aligned.o.cap
    src = cap.vintages(home)['latest'][:len(q)+1]
    dates = [r['month'] for r in src]
    x = np.array([[float(r[cap.ROUTES[k][0]]) for k in ROUTES] for r in src])
    require(np.max(abs(np.diff(np.log(x.sum(1)))-q)) < TOL, '64c output')
    clocks = {}
    for name, rule in PLAN['prices'].items():
        p = overlap.decompose(quotes, previous, cpi, rule)['price']
        require(np.array_equal(p[1:], original[rule][0]) and np.array_equal(p[:-1], original[rule][1]),
                '64c prices')
        clocks[name] = (p[1:], p[:-1])
    cases, tables = compare(x, dates, clocks)
    result = validate(dict(plan=PLAN, sha256_lf=sig, cases=cases))
    private_directory(out)
    return finish(out, result, tables)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('base', 'e', 'out'):
        cli.add_argument('--'+k, type=Path, required=True)
    cli.add_argument('--publish', action='store_true')
    args = cli.parse_args()
    answer = run(args.base, args.e, args.out)
    if args.publish:
        write_json(OUT, answer)
    for k, case in answer['cases'].items():
        print(k, case['full']['monthly']['now'], case['full']['monthly']['lag'])
