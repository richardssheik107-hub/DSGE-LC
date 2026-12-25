"""Retrospective stock information and cross-survey contrasts on unchanged quote dates."""
import argparse
from collections import Counter
from datetime import date
from math import log
from pathlib import Path

import numpy as np

from .record import (ROOT, VERIFY, check_hashes, close, digest, doc, fingerprints, finish,
                     intake, mapped, months, private_directory, read, require, rows, write_json)

PLAN = ROOT / 'references/lc_evidence_live_stock_plan_20261225.json'
require(digest(PLAN, True) == '998a7edefc79122d588b9ea05ce2c5654ad886ae393ee8f2832203414db9617b',
        'Changed comparison protocol')
P = read(PLAN)['market']
MONTHS = months(P['first'], P['seen_end'])
PRIOR = MONTHS.index(P['prior_end']) + 1
RAW = MONTHS.index(P['last_raw_week']) + 1
REG = {name: VERIFY / f'lc_evidence_{name}_20261225.json' for name in
       ('emp_market', 'emp216_join', 'survey_extension', 'survey_followup', 'late_overlap')}
FILES = [PLAN, Path(__file__).resolve(), *REG.values(), doc('intake')]
OUT = VERIFY / 'lc_evidence_live_stock_20261225.json'
LAYERS = ['smelter', 'downstream', 'other']


def shifted(month, delta):
    year, idx = map(int, month.split('-'))
    y, m = divmod(12 * year + idx - 1 + delta, 12)
    return f'{y:04}-{m + 1:02}'


def signed(path, source, table=None):
    return rows(path, read(REG[source])['local_sha256'][table or path.name])


def cutoff(stock, day):
    keys = sorted(stock)
    eligible = [(m, max(stock[m]['published'], stock[last]['published']))
                for last, m in zip(keys, keys[1:]) if m == shifted(last, 1)]
    available = [(m, stamp) for m, stamp in eligible if stamp[:10] < day]
    require(available, 'No adjacent published pair')
    return max(available)


def load(study):
    folder = study / '数据归档_20261225/归档A'
    older = study / '改期与市场_20261225'
    first = signed(older/'调查扩展A/月度/articles.csv', 'survey_extension')
    late = signed(older/'调查延续A/月度/late.csv', 'survey_followup')
    require(first[-1]['month'] == late[0]['month'] == '2026-02' and
            all(first[-1][k] == late[0][k] for k in ['stock_mysteel', 'published', 'source_url'])
            and first[-1]['sha256'] != late[0]['sha256'], 'Overlapping publication or capture changed')
    stock = mapped(first + late[1:], 'month')
    require(list(stock) == months('2024-01', P['seen_end']) and
            all(v['published'][:7] > m for m, v in stock.items()), 'Stock timing')
    markets = signed(folder/'03_market/emp_market_clocks.csv', 'emp_market', 'clocks.csv')
    joined = signed(folder/'07_calendars/emp216_join_clocks.csv', 'emp216_join', 'clocks.csv')
    primary = signed(folder/'03_market/emp_market_monthly.csv', 'emp_market', 'monthly.csv')
    require(len(markets) == len(joined) == 348 and
            primary == [q for q in markets if int(q['rank']) == P['primary_rank']], 'Quote archive')
    original = intake(study/'第一阶段_产业依据与方程检验/研究复核', 'lc_inventory.csv')
    weeks = mapped(original, 'date')
    require(len(weeks) == 118, 'Weekly coverage')
    ends = {d[:7]: weeks[d] for d in sorted(weeks)}
    chart = signed(older/'后期核验A/weekly_interval.csv', 'late_overlap')
    plotted = mapped(chart, 'date')
    linked = sorted(set(plotted) & set(weeks))
    require(len(linked) == 28, 'Cross-check labels')
    for d in linked:
        for item in LAYERS:
            require(float(plotted[d][item+'_lo']) <= float(weeks[d][item+'_t'])
                    <= float(plotted[d][item+'_hi']), 'Layer outside plotted bounds')
    tail = {d[:7]: plotted[d] for d in sorted(plotted) if d[:7] > P['last_raw_week']}
    require(list(tail) == MONTHS[RAW:PRIOR], 'Missing chart dates')
    by_rank = {}
    for src, row in zip(markets, joined, strict=True):
        require(all(src[k] == row[k] for k in src), 'Original market fields changed')
        rank, t, d = int(row['rank']), row['month'], row['day']
        require(row['contract'] == 'LC'+shifted(t, 1)[2:].replace('-', '') and d[:7] == t and
                date.fromisoformat(d).isoformat() == d, 'Contract or quote day')
        require(row['published'] == stock[t]['published'] and row['stock_sha256'] == stock[t]['sha256']
                and row['stock_url'] == stock[t]['source_url'], 'Wrong inventory batch')
        close(float(row['mysteel']), float(stock[t]['stock_mysteel']))
        for name, stamp in [('open', t+'-01'), ('pre_day', d)]:
            u, printed = cutoff(stock, stamp)
            require((u, printed) == (row[name+'_month'], row[name+'_published']), 'Visibility changed')
            close(float(row[name+'_mysteel']), float(stock[u]['stock_mysteel']))
        close(sum(float(row[x]) for x in ['sc', 'mica', 'salt']), float(row['q']))
        if t in ends:
            require(row['smm_label'] == ends[t]['date'], 'Weekly label')
            close(float(row['smm']), float(ends[t]['smelter_t']))
        else:
            require(not row['smm_label'] and not row['smm'], 'No original week')
        require(float(row['p216_lc_battery_wind']) > 0, 'Missing same-day price')
        by_rank.setdefault(rank, []).append(row)
    require(list(by_rank) == list(range(1, P['ranks_prior'][1]+1)), 'Clock ranks')
    for rank, table in by_rank.items():
        count = len(MONTHS) if rank <= P['ranks_with_seen'][1] else PRIOR
        require([r['month'] for r in table] == MONTHS[:count], 'Changed quote support')
        if rank > 1:
            require(all(r['day'] > prev['day'] for r, prev in zip(table, by_rank[rank-1])),
                    'Order of quote days')
    return by_rank, ends, tail, original, stock


def compose_total(raw, prev):
    """Additive log-change contributions. Preserve the stated total and any arithmetic gap."""
    total, lag = (float(x['stock_t']) for x in [raw, prev])
    step = log(total / lag)
    scale = step / (total - lag) if total != lag else 1. / lag
    parts = {key: scale * (float(raw[key+'_t']) - float(prev[key+'_t'])) for key in LAYERS}
    parts['discrepancy'] = scale * (float(raw['total_minus_three']) - float(prev['total_minus_three']))
    close(sum(parts.values()), step, 1.e-12)
    return dict(total=step, **parts)


def changes(table, ends):
    data = []
    for a, b in zip(table, table[1:]):
        t, prev = b['month'], a['month']

        def growth(key):
            return log(float(b[key]) / float(a[key]))

        d = dict(month=t, rank=int(b['rank']), day=b['day'], contract=b['contract'],
                 opening=b['open_month'], from_print=a['pre_day_month'], to_print=b['pre_day_month'],
                 D=growth('mysteel'), V=growth('pre_day_mysteel'),
                 before=log(float(b['open_mysteel']) / float(a['pre_day_mysteel'])),
                 within=log(float(b['pre_day_mysteel']) / float(b['open_mysteel'])),
                 H=log(float(b['mysteel']) / float(b['pre_day_mysteel'])),
                 L=log(float(a['pre_day_mysteel']) / float(a['mysteel'])),
                 q=growth('q'), deflator=growth('cpi'))
        close(d['D'], d['V'] + d['H'] + d['L'], 1.e-12)
        close(d['V'], d['before'] + d['within'], 1.e-12)
        for key, old in [('D', 'di'), ('V', 'pre_day_change'), ('q', 'dq')]:
            close(d[key], float(b[old]), 1.e-12)
        for name, key in [('SMM', 'spot'), ('Wind', 'p216_lc_battery_wind')]:
            d[name] = growth(key)
            for quote in P['quotes']:
                spread = log(float(b[quote]) / float(b[key]))
                d[name+'_'+quote] = spread
                field = ('basis' if quote == 'close' else 'basis_settle') if name == 'SMM' else 'p216_basis_'+quote
                close(spread, float(b[field]), 1.e-12)
        if t in ends:
            d.update(compose_total(ends[t], ends[prev]))
            d.update(S=growth('smm'), share=growth('smm')-d['total'], wedge=d['D']-growth('smm'))
            close(d['S'], float(b['smm_di']), 1.e-12)
        data.append(d)
    return data


def design(series, price, quote, mode):
    def col(k):
        return np.array([r[k] for r in series], dtype=float)
    b = col(('SMM' if price == 'SMM' else 'Wind')+'_'+quote)
    p = col('Wind' if price == 'Wind' else 'SMM')
    controls = [np.ones(len(b))]
    require(mode == 'raw' or len(b) >= 8, 'Too short for controlled estimates')
    if mode == 'nominal':
        controls.append(p)
    elif mode == 'expost':
        controls.extend([p - col('deflator'), col('q')])
    else:
        require(mode == 'raw', 'Unknown controls')
    return b, np.column_stack(controls)


def project(y, X):
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    require(rank == X.shape[1], 'Collinear controls')
    return y - X @ beta


def norm(v):
    n = float(np.linalg.norm(v))
    require(n > 1.e-12, 'No residual variation')
    return n


def corr(a, b):
    return float(a @ b) / (norm(a)*norm(b))


def extra(b, d, z, name):
    rb, rd = corr(b, z), corr(d, z)
    u, v = b - z * ((b @ z)/(z @ z)), d - z * ((d @ z)/(z @ z))
    projection = rb * rd
    rest = float(u @ v)/(norm(b)*norm(d))
    close(projection + rest, corr(b, d), 1.e-11)
    return {'corr_b_'+name: rb, 'corr_D_'+name: rd, 'projection_'+name: projection,
            'remainder_'+name: rest, 'conditional_'+name: corr(u, v)}


def evaluate(series, price, quote, mode, kind):
    b, X = design(series, price, quote, mode)
    names = ['D', 'V', 'before', 'within', 'H', 'L'] if kind == 'time' else [
        'D', 'S', 'total', 'share', 'wedge', *LAYERS, 'discrepancy']
    raw = np.column_stack([b, *[[r[k] for r in series] for k in names]])
    res = project(raw, X)
    b, d = res[:, 0], res[:, 1]
    w = b / (norm(b)*norm(d))
    r = dict(zip(names, res[:, 1:].T, strict=True))
    v = {'c_'+k: float(w @ x) for k, x in r.items()}
    if kind == 'time':
        close(v['c_D'], v['c_V'] + v['c_H'] + v['c_L'], 1.e-11)
        close(v['c_V'], v['c_before'] + v['c_within'], 1.e-11)
        if len(b) >= 8:
            v.update(extra(b, d, r['V'], 'V'))
        else:
            v.update(corr_b_V=corr(b, r['V']), corr_D_V=corr(d, r['V']))
    else:
        close(v['c_D'], v['c_total'] + v['c_share'] + v['c_wedge'], 1.e-11)
        close(v['c_total'], sum(v['c_'+k] for k in LAYERS+['discrepancy']), 1.e-11)
        for k in ['S', 'total']:
            v.update(extra(b, d, r[k], k))
        v['corr_b_share'] = corr(b, r['share'])
        v['corr_b_wedge'] = corr(b, r['wedge'])
        v['corr_S_given_D'] = extra(b, r['S'], d, 'D')['conditional_D']
    return v, w


def envelopes(ends, tail, table, weights):
    """Marginal bounds for C, preserving common level endpoints between successive changes."""
    require(len(weights) == PRIOR-1, 'Expected 21 weights')
    alpha = np.diff(np.r_[0., -weights, 0.])
    close(float(alpha.sum()), 0., 1.e-12)
    result = {k: [0., 0.] for k in ['total', 'S', 'share', 'wedge']}
    for r, a in zip(table[:PRIOR], alpha, strict=True):
        m, i = r['month'], float(r['mysteel'])
        if m in ends:
            s, t = float(ends[m]['smelter_t']), float(ends[m]['stock_t'])
            values = [t, s, s/t, i/s]
            pairs = [(x, x) for x in values]
        else:
            x = tail[m]
            sl, sh = (float(x['smelter_'+k]) for k in ['lo', 'hi'])
            yl, yh = (float(x['downstream_'+k]) + float(x['other_'+k]) for k in ['lo', 'hi'])
            require(0 < sl <= sh and 0 < yl <= yh, 'Invalid plot envelope')
            pairs = [(sl+yl, sh+yh), (sl, sh), (sl/(sl+yh), sh/(sh+yl)), (i/sh, i/sl)]
        for key, (low, high) in zip(result, pairs, strict=True):
            lo, hi = sorted([a * log(low), a * log(high)])
            result[key][0] += float(lo)
            result[key][1] += float(hi)
    return {k+'_'+bound: arr[j] for k, arr in result.items() for j, bound in enumerate(['lo', 'hi'])}


def leave(series, kind):
    """Keep all associated calendar endpoints and strict adjacent release checks for each row."""
    def references(r):
        used = {r['month'], shifted(r['month'], -1)}
        if kind == 'time':
            for key in ['from_print', 'to_print', 'opening']:
                used.update([r[key], shifted(r[key], -1)])
        return used
    for s in [shifted(series[0]['month'], -1), *[x['month'] for x in series]]:
        yield 'month', s, [x for x in series if s not in references(x)]
    for r in series:
        yield 'link', r['month'], [x for x in series if x['month'] != r['month']]


def groups(z):
    yield 'prior', z[:PRIOR-1], 'time'
    yield 'book', z[:RAW-1], 'layer'
    if len(z) == len(MONTHS)-1:
        yield 'seen', z[PRIOR-1:], 'time'
        yield 'pooled', z, 'time'


def window_stats(table, ends, original, stock):
    records = {}
    for key, group in [('prior', table[:PRIOR]), ('seen', table[PRIOR:])]:
        counts = Counter()
        for r in group:
            t, x = r['month'], r['day']
            counts['new_since_open'] += r['open_month'] != r['pre_day_month']
            counts['prev_at_quote'] += r['pre_day_month'] == shifted(t, -1)
            counts['two_back_at_quote'] += r['pre_day_month'] == shifted(t, -2)
            counts['same_day_excluded'] += any(v['published'][:10] == x for v in stock.values())
            counts['own_month_after_quote'] += r['published'][:10] > x
        delays = [(date.fromisoformat(r['published'][:10]) - date.fromisoformat(r['day'])).days
                  for r in group]
        records[key] = dict(levels=len(group), **counts, eventual_lag_calendar_days=[min(delays), max(delays)])
    gaps = [(date.fromisoformat(ends[r['month']]['date']) - date.fromisoformat(r['day'])).days
            for r in table[:RAW]]
    records.update(weekly_rows=len(original), arithmetic_traces=sum(float(x['total_minus_three']) != 0 for x in original),
                   raw_end_traces=sum(float(ends[t]['total_minus_three']) != 0 for t in MONTHS[:RAW]),
                   smm_calendar_gap=[min(gaps), max(gaps)], chart_matched_dates=28,
                   weekly_raw_levels=RAW, chart_levels=PRIOR-RAW,
                   publication_recapture='Same 2026-02 item, time, URL and value; distinct page digests')
    return records


def span(data, keys):
    def band(k):
        xs = [x[k] for x in data]
        return dict(low=min(xs), high=max(xs), negative=sum(v < 0 for v in xs))
    return dict(cases=len(data), support=[min(r['n'] for r in data), max(r['n'] for r in data)],
                values={k: band(k) for k in keys})


def run(study, out):
    work = private_directory(out)
    panel, ends, tail, raw, stock = load(study)
    stats, omit, intervals = [], [], []
    links = []
    main = {}
    timing = window_stats(panel[P['primary_rank']], ends, raw, stock)
    for rank, table in panel.items():
        z = changes(table, ends)
        links.extend(z)
        for block, part, kind in groups(z):
            for price in P['sources']:
                for quote in P['quotes']:
                    for mode in (['raw'] if block == 'seen' else ['raw', 'nominal', 'expost']):
                        if mode == 'raw' and price == 'Wind_fixed':
                            continue  # Same as Wind with an intercept alone.
                        label = dict(block=block, rank=rank, price=price, quote=quote, mode=mode)
                        summary, weights = evaluate(part, price, quote, mode, kind)
                        stats.append(dict(**label, n=len(part), **summary))
                        if block == 'prior':
                            limit = envelopes(ends, tail, table, weights)
                            intervals.append(dict(**label, **limit))
                        if rank != P['primary_rank']:
                            continue
                        key = '.'.join([block, price, quote, mode])
                        if mode == 'expost' or (price == 'SMM' or block == 'seen'):
                            main[key] = dict(n=len(part), **summary)
                            if block == 'prior' and mode == 'expost':
                                main[key]['chart'] = limit
                        if mode != 'expost':
                            continue
                        for form, drop, kept in leave(part, kind):
                            result = evaluate(kept, price, quote, mode, kind)[0]
                            omit.append(dict(**label, form=form, dropped=drop, n=len(kept), **result))

    def rectangular(records):
        names = dict.fromkeys(k for r in records for k in r)
        return [dict.fromkeys(names, '') | r for r in records]

    stability = {}
    flags = [(i, r['month']) for i, table in panel.items() for r in table if r['settle_in_range'] != 'True']
    bad = {i for i, _ in flags}
    for block, _, kind in groups(changes(panel[P['primary_rank']], ends)):
        for quote in P['quotes']:
            keys = ['c_D']
            if kind == 'time':
                keys += ['corr_b_V']
                if block != 'seen':
                    keys += ['conditional_V']
            else:
                keys += ['corr_b_S', 'corr_b_total', 'c_share', 'c_wedge']
            for form in (['ranks'] if block == 'seen' else ['ranks', 'month', 'link']):
                variants = stats if form == 'ranks' else omit
                active = [r for r in variants if r['block'] == block and r['price'] == 'SMM' and
                          r['quote'] == quote and r['mode'] == ('raw' if block == 'seen' else 'expost')
                          and r.get('form', 'ranks') == form]
                entry = span(active, keys)
                if form == 'ranks' and quote == 'settle':
                    entry['without_flagged_ranks'] = span([r for r in active if r['rank'] not in bad], keys)
                stability['.'.join([block, quote, form])] = entry
    report = dict(sha256_lf=fingerprints(FILES), design='as-of inventory, layers, ex-post contrasts',
                  quote_rows=sum(map(len, panel.values())), timing=timing, range_alerts=[list(r) for r in flags],
                  counts=dict(links=len(links), estimates=len(stats), omissions=len(omit), bounds=len(intervals)),
                  primary=main, stability=stability)
    return finish(work, report, {'linked.csv': rectangular(links), 'estimates.csv': rectangular(stats),
                                  'omitted.csv': rectangular(omit), 'bounds.csv': intervals})


def verify(r):
    check_hashes(r, FILES)
    require(r['quote_rows'] == 348 and r['counts']['links'] == 334 and
            r['range_alerts'] == [[7, '2025-08']] and set(r['local_sha256']) ==
            {'linked.csv', 'estimates.csv', 'omitted.csv', 'bounds.csv'}, 'Wrong archive')
    for key, v in r['primary'].items():
        block, price, quote, mode = key.split('.')
        require(v['n'] == dict(prior=21, pooled=25, seen=4, book=16)[block] and
                (block != 'seen' or mode == 'raw'), 'Support or controls')
        if block == 'book':
            close(v['c_D'], v['c_total'] + v['c_share'] + v['c_wedge'])
            close(v['c_total'], sum(v['c_'+k] for k in LAYERS+['discrepancy']))
        else:
            close(v['c_D'], v['c_V'] + v['c_H'] + v['c_L'])
            close(v['c_V'], v['c_before'] + v['c_within'])
            if block != 'seen':
                close(v['c_D'], v['projection_V'] + v['remainder_V'])
        if 'chart' in v:
            x = v['chart']
            require(all(x[k+'_lo'] <= x[k+'_hi'] for k in ['total', 'S', 'wedge', 'share']) and
                    x['S_lo'] + x['wedge_hi'] - 1.e-9 <= v['c_D'] <= x['S_hi'] + x['wedge_lo'] + 1.e-9,
                    'Chart consistency')
    return True


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--study', required=True, type=Path)
    a.add_argument('--out', required=True, type=Path)
    a.add_argument('--publish', action='store_true', help='Write an aggregate certificate once')
    opts = a.parse_args()
    report = run(opts.study, opts.out)
    verify(report)
    if opts.publish:
        write_json(OUT, report)
    else:
        require(report == read(OUT), 'Certificate mismatch')
    print(report['counts'])
