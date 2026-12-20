"""Pre-signing LC quotes for disclosed Wanrun procurement dates, 2022H1.

Condition on the exact number of signing dates per month x weekday. The reference
distribution is hypothetical. Undisclosed purchases, delivery dates, quantities
and information actually observed by the buyer are not recovered here.
"""
import argparse
from bisect import bisect_left
from calendar import monthrange
from collections import defaultdict
from datetime import date, datetime, timedelta
from itertools import combinations
from math import comb, isfinite, log, prod
from pathlib import Path

import numpy as np

from . import firm_orders as orders
from .record import (VERIFY, check_hashes, close, doc, finish, fingerprints, measurement,
                     private_directory, read, require, rows, write_json)

OUT = VERIFY/'lc_evidence_wanrun_timing_20261220.json'
FILES = [*orders.FILES, orders.REPORT, doc('measurement'), Path(__file__).resolve()]
TABLE = '碳酸锂重大采购.csv'
PLAN = dict(start='2022-01-01', end='2022-06-30', windows=[5, 10], primary=5,
            draws=99999, seed=202612207001, tolerance=1.e-12, threshold_wan=5000, last_days=7,
            modes=['calendar', 'quote_days', 'large', 'month_end', 'without_final_events', 'month_block'],
            extra_after_first_run=['without_final_events', 'month_block'],
            note='One event per date, last quote strictly before that date. Log difference '
                 'times 100. Within-month and weekday mean gaps weighted by matched event days. '
                 'Separate checks on quoted days, >=5000 wan contracts, last seven days. '
                 'No causal or industry inference. No imputation of tonnes, absent orders or plans.')


def inputs(base):
    meta = read(orders.REPORT)
    orders.validate(meta)
    folder = base/'排产时点_20261220/企业实单/正式核验'
    require(read(folder/'audit.json') == meta, 'Changed contract archive')
    source = rows(folder/TABLE, meta['local_sha256'][TABLE])
    home = base/'第一阶段_产业依据与方程检验/研究复核'
    prices = [(date.fromisoformat(r['date']), float(r['P']))
              for r in measurement(home, 'daily_local.csv', '计算结果') if r['P']]
    require(len(source) == len({r['row'] for r in source}) == 46 and
            all(r['WRY'] in ('履行完毕', '正在履行') for r in source), 'Contracts')
    return source, prices


def quotes(prices, d):
    dates, values = prices
    j = bisect_left(dates, d)-1
    require(j >= max(PLAN['windows']) and dates[j] < d, 'Short pre-event history')
    out = dict(end=dates[j].isoformat(), quoted=d in dates)
    for h in PLAN['windows']:
        out[f'start{h}'] = dates[j-h].isoformat()
        out[f'r{h}'] = 100*log(values[j]/values[j-h])
    return out


def panel(source, prices):
    dates, values = zip(*prices, strict=True)
    require(list(dates) == sorted(set(dates)) and all(isfinite(p) and p > 0 for p in values),
            'Quote sequence')
    begin, end = map(date.fromisoformat, (PLAN['start'], PLAN['end']))
    contracts = defaultdict(list)
    for r in source:
        d = datetime.strptime(r['signed'], '%Y/%m/%d').date()
        if begin <= d <= end:
            contracts[d].append(r)
    result = []
    for i in range((end-begin).days+1):
        d = begin+timedelta(days=i)
        same = contracts[d]
        largest = max((float(r['wan']) for r in same), default=0.)
        result.append(dict(date=d.isoformat(), month=d.month, weekday=d.weekday(),
                           final_week=d.day > monthrange(d.year, d.month)[1]-PLAN['last_days'],
                           signed=bool(same), n=len(same), largest=largest,
                           ids='|'.join(r['row'] for r in same), **quotes((dates, values), d)))
    return result


def eligible(r, mode):
    if mode == 'quote_days':
        return r['quoted']
    if mode == 'without_final_events':
        return not (r['signed'] and r['final_week'])
    if mode == 'large':
        # Remove small-only signing dates entirely. They cannot become controls.
        return not r['signed'] or r['largest'] >= PLAN['threshold_wan']
    return True


def alternatives(a, k):
    """Enumerate all within-cell labels and check the analytic randomization variance."""
    n = len(a)
    require(0 < k < n, 'Need signing and comparison dates')
    possible = np.array(list(combinations(range(n), k)))
    sums = a[possible].sum(axis=1)
    gaps = sums/k-(a.sum(axis=0)-sums)/(n-k)
    variance = a.var(axis=0, ddof=1)*(1/k+1/(n-k))
    require(len(gaps) == comb(n, k) and np.max(abs(gaps.mean(axis=0))) < 1.e-11 and
            np.allclose(gaps.var(axis=0), variance, rtol=1.e-11, atol=1.e-12),
            'Randomization variance')
    return gaps


def compare(panel, mode):
    require(mode in PLAN['modes'], 'Scope')
    rng = np.random.default_rng(PLAN['seed']+PLAN['modes'].index(mode))
    groups = defaultdict(list)
    for r in panel:
        if eligible(r, mode):
            weekday = None if mode == 'month_block' else r['weekday']
            last = r['final_week'] if mode in ('month_end', 'month_block') else None
            groups[r['month'], weekday, last].append(r)
    logs, counts, active = [], [], []
    obs = np.zeros((2, 2))
    stats, variance = np.zeros((PLAN['draws'], 2)), np.zeros(2)
    for (month, day, last), records in sorted(groups.items()):
        mask = np.array([r['signed'] for r in records], dtype=bool)
        k, n = int(mask.sum()), len(mask)
        key = dict(mode=mode, month=month, weekday=day, final_week=last, dates=n, signed=k,
                   controls=n-k, used=0 < k < n)
        counts.append(key)
        if not key['used']:
            continue
        a = np.array([[r[f'r{h}'] for h in PLAN['windows']] for r in records])
        means = np.array([a[mask].mean(axis=0), a[~mask].mean(axis=0)])
        delta = means[0]-means[1]
        options = alternatives(a, k)
        require(np.min(np.max(abs(options-delta), axis=1)) < 1.e-11, 'Observed assignment')
        # Shared draws for the two horizons. Uniform subset within each stratum.
        draw = rng.integers(len(options), size=len(stats))
        stats += k*options[draw]
        variance += k*k*options.var(axis=0)
        obs += k*means
        active.append((month, n, k, delta))
        for i, h in enumerate(PLAN['windows']):
            logs.append(dict(**key, window=h, signed_mean=means[0, i], control_mean=means[1, i],
                             difference=delta[i], alternatives=len(options)))
    total = sum(k for _, _, k, _ in active)
    require(total > 0, 'No overlap')
    stats /= total
    obs /= total
    result = {}
    for i, h in enumerate(PLAN['windows']):
        delta = float(obs[0, i]-obs[1, i])
        close(sum(k*x[i] for _, _, k, x in active)/total, delta, 1.e-12)
        exceed = int(np.sum(abs(stats[:, i]) >= abs(delta)-PLAN['tolerance']))
        omit = {}
        for mo in range(1, 7):
            kept = [(k, x) for j, _, k, x in active if j != mo]
            denom = sum(k for k, _ in kept)
            omit[str(mo)] = float(sum(k*x[i] for k, x in kept)/denom) if denom else None
        result[str(h)] = dict(event=float(obs[0, i]), comparison=float(obs[1, i]), gap=delta,
                              exceed=exceed, reference_tail=(1+exceed)/(len(stats)+1),
                              randomization_sd=float(variance[i]**.5/total), omit_month=omit)
    eligible_signs = sum(c['signed'] for c in counts)
    summary = dict(eligible=eligible_signs, excluded=sum(r['signed'] for r in panel)-eligible_signs,
                   unmatched=eligible_signs-total, events=total, strata=len(active),
                   controls=sum(n-k for _, n, k, _ in active),
                   assignments=prod(comb(n, k) for _, n, k, _ in active), horizons=result)
    return summary, counts, logs


def split_by_week(data, cases):
    """Post hoc accounting using exactly the same unmatched-day controls as the main case."""
    signed = [r for r in data if r['signed']]
    counts = sum(r['final_week'] for r in signed)
    split = dict(final_days=counts, earlier_days=len(signed)-counts, horizons={})
    for h in PLAN['windows']:
        col = f'r{h}'
        differences = defaultdict(list)
        for r in signed:
            controls = [a[col] for a in data if not a['signed'] and a['weekday'] == r['weekday']
                        and a['month'] == r['month']]
            require(controls, 'Every primary event needs a control')
            differences[r['final_week']].append(r[col]-sum(controls)/len(controls))
        early, late = (float(np.mean(differences[k])) for k in (False, True))
        key = str(h)
        start, mid, end = [cases[k]['horizons'][key]['gap']
                           for k in ('calendar', 'without_final_events', 'month_end')]
        close(mid, early, 1.e-12)
        close(start, (early*(len(signed)-counts)+late*counts)/len(signed), 1.e-12)
        split['horizons'][key] = dict(earlier=early, final=late, drop_final=mid-start,
                                      change_controls=end-mid)
    return split


def validate(v):
    check_hashes(v, FILES)
    require(v['plan'] == PLAN and list(v['cases']) == PLAN['modes'] and
            v['source_rows'] == 46 and v['orders'] == 39 and v['dates'] == 26 and
            v['calendar'] == 181 and v['not_quoted'] == 1, 'Universe')
    require(v['cases']['quote_days']['eligible'] == v['dates']-v['not_quoted'] and
            v['cases']['calendar']['eligible'] == v['cases']['month_end']['eligible'] == 26,
            'Eligibility')
    for r in v['cases'].values():
        require(r['events']+r['unmatched'] == r['eligible'] == v['dates']-r['excluded'] and
                r['excluded'] >= 0 and r['unmatched'] >= 0 and
                0 < r['strata'] <= min(r['events'], r['controls']) and r['assignments'] >= 2 and
                list(r['horizons']) == ['5', '10'], 'Comparison support')
        for z in r['horizons'].values():
            close(z['gap'], z['event']-z['comparison'], 1.e-12)
            require(0 <= z['exceed'] <= PLAN['draws'] and z['randomization_sd'] > 0 and
                    list(z['omit_month']) == list('123456') and
                    all(isfinite(y) for y in z['omit_month'].values()), 'Sensitivity')
            close(z['reference_tail'], (1+z['exceed'])/(PLAN['draws']+1), 1.e-15)
    split, cases = v['split'], v['cases']
    a, b = split['earlier_days'], split['final_days']
    require(a+b == v['dates'] and a == cases['without_final_events']['events'] ==
            cases['month_end']['events'] and b == cases['month_end']['unmatched'] and
            cases['month_block']['events'] == cases['calendar']['events'] == v['dates'] and
            list(split['horizons']) == ['5', '10'], 'Final week support')
    for h, z in split['horizons'].items():
        start, mid, end = [cases[k]['horizons'][h]['gap'] for k in
                           ('calendar', 'without_final_events', 'month_end')]
        close((a*z['earlier']+b*z['final'])/(a+b), start, 1.e-12)
        close(z['earlier'], mid, 1.e-12)
        close(mid-start, z['drop_final'], 1.e-12)
        close(end-mid, z['change_controls'], 1.e-12)
    if 'local_sha256' in v:
        require(set(v['local_sha256']) == {'dates.csv', 'strata.csv', 'differences.csv'} and
                all(len(x) == 64 for x in v['local_sha256'].values()), 'Private digests')
    return v


def run(base, out):
    source, market = inputs(base)
    data = panel(source, market)
    days = [r for r in data if r['signed']]
    v = dict(plan=PLAN, sha256_lf=fingerprints(FILES), source_rows=len(source),
             orders=sum(r['n'] for r in days), dates=len(days), calendar=len(data),
             not_quoted=sum(not r['quoted'] for r in days), cases={})
    strata, differences = [], []
    for label in PLAN['modes']:
        v['cases'][label], counts, logs = compare(data, label)
        strata.extend(counts)
        differences.extend(logs)
    v['split'] = split_by_week(data, v['cases'])
    validate(v)
    finish(private_directory(out), v, {'dates.csv': data, 'strata.csv': strata,
                                       'differences.csv': differences})
    return validate(v)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    v = run(args.base, args.out)
    if args.publish:
        write_json(OUT, v)
    print(v['orders'], v['dates'], v['cases']['calendar']['horizons']['5'])
