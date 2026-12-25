"""Section 303. Date-gated public production plans and contemporaneous price/output comovement.

Never bridge omitted months. One quote per spot date. An early publication can
precede the second quote without preceding the start of the measured return.
"""
import argparse
from calendar import monthrange
from datetime import date, datetime
from itertools import product
from math import log, log1p
from pathlib import Path

import numpy as np

from . import plan_levels as pl, sc_growth as gr
from .record import (ROOT, VERIFY, check_hashes, close, fingerprints, finish, mapped, months,
                     private_directory, read, require, rows, write_json)


DOC = ROOT/'references/lc_evidence_sc_plan_signal_20261225.json'
OUT = VERIFY/DOC.name
PLAN = read(DOC)
FILES = list(dict.fromkeys([*pl.FILES, pl.OUT, *gr.FILES, gr.OUT, DOC, Path(__file__).resolve()]))
LEVELS = months(*PLAN['levels'])
DATES = LEVELS[1:]
WINDOWS = {k: months(*v) for k, v in PLAN['windows'].items()}
RANKS = PLAN['ranks']
MAIN = PLAN['main_rank']
NAMES = PLAN['score']
FILTERS = list(PLAN['filters'])
TABLES = ['levels.csv', 'links.csv', 'scores.csv', 'overlap.csv']


def ordering(old, new, previous, current, target):
    """Compare calendar dates. Never treat a time on the quote date as strictly early."""
    a, b = (datetime.strptime(t, '%Y-%m-%d %H:%M') for t in (old, new))
    start, end = date.fromisoformat(previous), date.fromisoformat(current)
    first = date.fromisoformat(target+'-01')
    require(a < b and start < first <= end and current[:7] == target, 'Date ordering')
    valid = b.date() < end
    return dict(prior=valid, all=True, both_legs=valid and a.date() < start,
                before_month=valid and b.date() < first, within_month=valid and b.date() >= first,
                start_known=b.date() < start, order='prior' if valid else
                'same_day' if b.date() == end else 'late', prior_leg=a.date() < start,
                plan_pre_month=b.date() < first, start_tie=b.date() == start,
                lead_days=(end-b.date()).days)


def levels(base, night):
    old = mapped(pl.ex.pe.pv.co.archived(base/'生产决策_20261220/Mysteel'), 'month')
    new = mapped(rows(night/'排产延续A/核验/monthly.csv',
                      read(pl.ex.fe.OUT)['local_sha256']['monthly.csv']), 'month')
    overlap = []
    for t in sorted(set(old) & set(new)):
        a, b = old[t], new[t]
        close(float(a['planned_t']), float(b['planned_t']))
        require(b['plan_reported'] <= a['plan_reported'], 'Earliest archive')
        overlap.append(dict(month=t, earlier_archive=a['plan_reported'], extended_archive=b['plan_reported'],
                            earlier_url=a['plan_url'], extended_url=b['plan_url'],
                            earlier_sha256=a['plan_sha256'], extended_sha256=b['plan_sha256']))
    require([r['month'] for r in overlap] == ['2025-08', '2025-09'], 'Archive join')
    plan = {**old, **new}
    targets, _, _, route, days = gr.rs.os.load(base, night)
    require(targets == DATES and list(route.shape) == [25, 4] and
            gr.rs.os.PLAN['routes'] == ['sc', 'mica', 'salt', 'recycle'], '295 route levels')
    result = []
    for j, t in enumerate(LEVELS):
        r = plan[t]
        d = monthrange(*map(int, t.split('-')))[1]
        require(d == days[j] and r['plan_is_forecast'] == 'True' and r['unit'] == 't' and
                r['reported_zone'] == 'China_site_wall_time' and r['plan_reported'] < r['reported'],
                'Dated public survey')
        result.append(dict(month=t, days=d, planned_t=int(r['planned_t']), half_t=float(r['plan_half_t']),
                           primary_t=float(route[j, :3].sum()), sc_t=float(route[j, 0]),
                           release=r['plan_reported'], plan_url=r['plan_url'], raw_sha256=r['plan_sha256'],
                           plan_rate_compatible=r['plan_rate_compatible'],
                           actual_sample_changed=r.get('sample_changed', 'not_coded')))
    return result, overlap


def links(night, data):
    terms = rows(night/'预告水平A/terms.csv', read(pl.OUT)['local_sha256']['terms.csv'])
    history = rows(night/'执行分析B/history.csv', read(pl.ex.OUT)['local_sha256']['history.csv'])
    cpi = mapped([a for a in rows(pl.ex.qc.q.lo.NBS) if a['series'] == 'CPI' and a['measure'] == 'mom'],
                 'month')
    quotes = rows(night/'报价时点E/links.csv', read(pl.ex.qc.OUT)['local_sha256']['links.csv'])
    by_key = {(int(a['key']), a['month'], a['quote']): a for a in quotes
              if a['kind'] == 'rank' and int(a['key']) in RANKS}
    require(len(by_key) == 2 * len(LEVELS)*len(RANKS), 'One pair of quote records per rank')
    result = []
    for j, (a, b, term, h) in enumerate(zip(data[:-1], data[1:], terms, history, strict=True)):
        u, t = a['month'], b['month']
        require(t == DATES[j] == term['month'] == h['month'] and
                b['release'] == h['plan_release'] and int(h['days']) == b['days']-a['days'] and
                cpi[u]['release_date'] == term['cpi'], '259b date and calendar')
        amount = {k: log(b[k+'_t']/a[k+'_t']) for k in PLAN['output']}
        g, d = log(b['planned_t']/a['planned_t']), log(b['days']/a['days'])
        close(g, float(term['plan_to_plan']), 1.e-13)
        month_rows = []
        for k in RANKS:
            r, mirror = [by_key[k, t, q] for q in ('close', 'settlement')]
            require(all(r[key] == mirror[key] for key in
                        ('previous', 'current', 'old_spot', 'spot', 'inflation', 'range_ok')),
                    'Deduplicate close and settlement spot')
            previous = by_key[k, u, 'close']
            require(r['current'][:7] == t and r['previous'][:7] == u and
                    r['previous'] == previous['current'] and previous['spot'] == r['old_spot'],
                    'Adjacent quotes')
            if k == MAIN:
                require(r['previous'] == h['close_date'], '259b previous quote')
                close(float(term['nominal']), float(previous['spot'])-float(previous['old_spot']), 1.e-13)
            clock = ordering(a['release'], b['release'], r['previous'], r['current'], t)
            p = float(r['spot'])-float(r['old_spot'])
            inflation = log1p(float(cpi[t]['rate_pct'])/100.)
            close(inflation, float(r['inflation']), 1.e-12)
            when = cpi[t]['release_date']
            month_rows.append(dict(month=t, rank=k, previous=r['previous'], current=r['current'],
                                   old_release=a['release'], release=b['release'], **clock,
                                   current_cpi=when, cpi_early=when < r['current'],
                                   previous_cpi=cpi[u]['release_date'],
                                   previous_cpi_at_plan=cpi[u]['release_date'] < b['release'][:10],
                                   plan=g, days=d, **amount, nominal=p, real=p-float(r['inflation']),
                                   plan_daily=g-d, primary_daily=amount['primary']-d, sc_daily=amount['sc']-d,
                                   future_range_ok=r['range_ok'] == 'True'))
        require(all(x['current'] < y['current'] and x['previous'] < y['previous']
                    for x, y in zip(month_rows, month_rows[1:])), 'Trading ranks ordered')
        for r in month_rows:
            r['common'] = all(v['prior'] for v in month_rows)
            result.append(r)
    return result


def score(x):
    """Use the original P,Y denominator on both components, even for a perfect projection."""
    if len(x) < PLAN['minimum']:
        return 'short', None
    p, y, g = (x-x.mean(0)).T
    z = np.linalg.norm([p, y, g], axis=1)
    if not np.isfinite(z).all() or min(z) < 1.e-14:
        return 'constant_or_invalid', None
    a, b, c = p/z[0], y/z[1], g/z[2]
    py, pg, yg = a@b, a@c, b@c
    aligned = pg*yg
    residual = (a-pg*c)@(b-yg*c)
    close(py, aligned+residual, 1.e-12)
    return 'ok', list(map(float, [py, pg, yg, aligned, residual]))


def bounds(points):
    good = [a for a in points if a is not None]
    if not good:
        return None
    return [np.min(good, axis=0).tolist(), np.max(good, axis=0).tolist()]


def clocks(panel):
    record = {}
    for w, span in WINDOWS.items():
        result = []
        for rank in RANKS:
            a = [r for r in panel if r['rank'] == rank and r['month'] in span]
            require([r['month'] for r in a] == span, 'Clock group')
            counts = {k: sum(r[k] for r in a) for k in [*FILTERS, 'cpi_early', 'start_tie']}
            counts.update({k: sum(r['order'] == k for r in a) for k in ['same_day', 'late']})
            result.append(dict(rank=rank, **counts, range_flags=sum(not r['future_range_ok'] for r in a)))
        record[w] = result
    return record


def grid():
    return product(WINDOWS, FILTERS, PLAN['price'], PLAN['output'], PLAN['units'])


def analyze(panel):
    blocks, details = [], []
    for w, subset, price, route, unit in grid():
        group = dict(window=w, subset=subset, price=price, route=route, unit=unit)
        suffix = '_daily' if unit == 'daily' else ''
        full, main_delete, every = [], [], []
        for rank in RANKS:
            cohort = [r for r in panel if r['month'] in WINDOWS[w] and r['rank'] == rank and r[subset]]
            x = np.array([[r[price], r[route+suffix], r['plan'+suffix]] for r in cohort], dtype=float)
            for i in range(-1, len(x)):
                sample = np.delete(x, i, axis=0) if i >= 0 else x
                status, numbers = score(sample)
                terms = dict(zip(NAMES, numbers if numbers else ['']*len(NAMES), strict=True))
                details.append(dict(**group, rank=rank, n=len(sample), status=status,
                                    omit=cohort[i]['month'] if i >= 0 else '', **terms))
                if i == -1:
                    full.append(numbers)
                elif rank == MAIN:
                    main_delete.append(numbers)
                every.append(numbers)
        blocks.append(dict(**group, ranks=full, omit10=bounds(main_delete), sensitivity=bounds(every),
                           seen=len(every), valid=sum(a is not None for a in every)))
    return blocks, details


def check_295(day, details):
    """Check all 2 routes x 20 quote labels x 25 omissions x 2 calendar conventions."""
    import csv
    from .record import digest

    file = day/'月度分解A/changes.csv'
    require(digest(file) == read(gr.OUT)['local_sha256']['changes.csv'], '295 archive')
    ours = {(r['route'], r['rank'], r['omit'], r['unit']): r['py'] for r in details
            if (r['window'], r['subset'], r['price']) == ('all', 'all', 'real')}
    require(len(ours) == 1000, '295 distinct spot comparisons')
    checked = set()
    with file.open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            if (r['sensitivity'], r['span'], r['relation']) != ('', 'all', 'P'):
                continue
            k, field = r['clock'].split('_')
            i = int(r['omit'])
            for unit, name in (('monthly', 'corr'), ('daily', 'corr_per_day')):
                idx = (r['route'], int(k), DATES[i] if i >= 0 else '', unit)
                close(ours[idx], float(r[name]), 1.e-12)
                checked.add((idx, field))
    require(checked == set(product(ours.keys(), ['close', 'settlement'])), 'Match every 295 pair')
    return len(checked)


def validate(v):
    check_hashes(v, FILES)
    pl.validate(read(pl.OUT))
    gr.validate(read(gr.OUT))
    require(v['plan'] == PLAN and WINDOWS == dict(all=DATES, early=pl.ex.EARLY, late=pl.ex.NEW)
            and RANKS == list(range(1, 11)) and set(v['local_sha256']) == set(TABLES)
            and v['matched_295'] == 2000, 'Registered references')
    require(v['counts']['levels'] == len(LEVELS) and v['counts']['links'] == 240 and
            v['counts']['groups'] == len(v['groups']) == len(list(grid())) and
            v['counts']['scores'] == sum(b['seen'] for b in v['groups']), 'Full run')
    for w, span in WINDOWS.items():
        for k, a in zip(RANKS, v['clocks'][w], strict=True):
            require(a['rank'] == k and a['all'] == len(span) == a['prior']+a['late']+a['same_day']
                    and a['prior'] == a['before_month']+a['within_month'] and
                    a['both_legs'] <= a['prior'] and a['common'] <= a['prior'] and
                    a['cpi_early'] == a['start_known'] == 0, 'Timing')
    for keys, block in zip(grid(), v['groups'], strict=True):
        require(tuple(block[k] for k in ('window', 'subset', 'price', 'route', 'unit')) == keys, 'Group')
        w, f, *_ = keys
        counts = [k[f] for k in v['clocks'][w]]
        require(block['seen'] == sum(n+1 for n in counts) and
                block['valid'] == sum((n >= 4) + n*(n > 4) for n in counts), 'Retain short cases')
        for n, r in zip(counts, block['ranks'], strict=True):
            if n < PLAN['minimum']:
                require(r is None, 'Too short for correlation')
                continue
            require(len(r) == len(NAMES) and np.isfinite(r).all() and max(map(abs, r)) <= 1+1.e-12,
                    'Observed bounds')
            close(r[1]*r[2], r[3], 1.e-12)
            close(r[3]+r[4], r[0], 1.e-12)
        for key, valid in [('omit10', counts[MAIN-1] > 4), ('sensitivity', max(counts) >= 4)]:
            x = block[key]
            require((x is not None) == valid, 'Omissions with sufficient coverage')
            if valid:
                lo, hi = np.asarray(x)
                require(lo.shape == hi.shape == (len(NAMES),) and
                        ((-1-1.e-12 <= lo) & (lo <= hi) & (hi <= 1+1.e-12)).all(), 'Deletion bounds')
    return v


def run(base, night, day, out):
    private_directory(out)
    raw, overlap = levels(base, night)
    panel = links(night, raw)
    groups, detail = analyze(panel)
    result = dict(plan=PLAN, sha256_lf=fingerprints(FILES), clocks=clocks(panel),
                  matched_295=check_295(day, detail), groups=groups,
                  counts=dict(levels=len(raw), links=len(panel), groups=len(groups), scores=len(detail)))
    validate(dict(result, local_sha256=dict.fromkeys(TABLES)))
    return finish(out, result, dict(zip(TABLES, (raw, panel, detail, overlap), strict=True)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('base', 'night', 'day', 'out'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--publish', action='store_true')
    args = p.parse_args()
    result = run(args.base, args.night, args.day, args.out)
    if args.publish:
        write_json(OUT, result)
    print(result['counts'])
    for section in result['groups']:
        if section['subset'] == 'prior' and section['price'] == 'nominal':
            print(section['window'], section['route'], section['unit'], section['ranks'][MAIN-1])
