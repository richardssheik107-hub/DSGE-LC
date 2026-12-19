"""Exploratory exact-date weekly price, output and smelter-stock diagnostics."""
import argparse
from pathlib import Path

import numpy as np

from . import weekly_link_inputs as src, weekly_link_scale as scale
from .record import (VERIFY, check_hashes, close, fingerprints, finish,
                     private_directory, read, require)

OUT = VERIFY / 'lc_evidence_weekly_link_20261220.json'
FILES = [*src.FILES, *scale.FILES, Path(__file__).resolve()]
PLAN = src.PLAN
PARTS = ['brine', 'mica', 'spodumene', 'residual']


def windows(rows, mode, h, stock=False):
    """The regularity check must come before removing incomplete observations."""
    for i in range(len(rows)-h):
        w = rows[i:i+h+1]
        if any(b['date']-a['date'] != src.WEEK for a, b in zip(w, w[1:])):
            continue
        if any(t[mode] is None or (stock and t['smelter'] is None) for t in w):
            continue
        yield w


def corr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    require(len(x) >= 3 and x.shape == y.shape, 'Pair count')
    a, b = x-x.mean(), y-y.mean()
    den = np.linalg.norm(a)*np.linalg.norm(b)
    require(den > 0 and np.isfinite(den), 'Both variables must vary')
    return float((a @ b)/den)


def ranks(x):
    _, index, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (counts.cumsum()-(counts-1)/2)[index]


def support(x, y, use):
    return dict(n=int(use.sum()), r=corr(x[use], y[use]))


def robust(x, y, spans, selected):
    # Remove every contrast containing a given dated node, never splice the endpoints.
    bounds = []
    for width in (1, 28):
        rr = []
        for d in sorted(set(spans.ravel())):
            # All adjacent nodes within a retained span are exactly seven days apart.
            hit = ((spans >= d) & (spans < d+width)).any(axis=1)
            rr.append(corr(x[~hit], y[~hit]))
        bounds.append([min(rr), max(rr)])
    out = dict(n=len(x), r=corr(x, y), rank=corr(ranks(x), ranks(y)),
               omit_date=bounds[0], omit_28d=bounds[1])
    for k, vector in (('omit_peak_x', x), ('omit_peak_y', y)):
        extreme = np.abs(vector) == np.max(np.abs(vector))
        out[k] = corr(x[~extreme], y[~extreme])
    for key, mask in selected.items():
        out[key] = support(x, y, mask)
    return out


def additive(dp, dq):
    """Contribution of all weekly cross-products to the multi-week correlation."""
    a, b = dp-dp.mean(axis=0), dq-dq.mean(axis=0)
    den = np.linalg.norm(a.sum(axis=1))*np.linalg.norm(b.sum(axis=1))
    require(den > 0, 'Multi-week variance')
    matrix = (a.T @ b)/den
    out = dict(same=float(matrix.trace()), price_date_first=float(np.triu(matrix, 1).sum()),
               quantity_date_first=float(np.tril(matrix, -1).sum()))
    close(sum(out.values()), corr(dp.sum(axis=1), dq.sum(axis=1)))
    return out, matrix


def split_quantity(before, after, parts_before, parts_after):
    """Exact log-change decomposition, with the analytic zero-change limit."""
    delta = after-before
    unit = np.divide(np.log(after/before), delta, out=1./before, where=delta != 0)
    contributions = (parts_after-parts_before)*unit[:, None]
    require(np.allclose(contributions.sum(axis=1), np.log(after/before),
                        rtol=0, atol=1e-12), 'Component log identity')
    return contributions


def composition(w, x, y, first, last):
    q = np.array([[v[first]['q'], v[last]['q']] for v in w], dtype=float)
    items = np.array([[[v[i][k] for k in PARTS] for i in (first, last)] for v in w], dtype=float)
    changes = split_quantity(q[:, 0], q[:, 1], items[:, 0], items[:, 1])
    centered = x-x.mean()
    den = np.linalg.norm(centered)*np.linalg.norm(y-y.mean())
    out = {key: float(centered @ col/den) for key, col in zip(PARTS, changes.T)}
    close(sum(out.values()), corr(x, y))
    require(np.allclose(changes.sum(axis=1), y, rtol=0, atol=1e-12), 'Quantity alignment')
    return out


def inspect(rows, holidays, mode, h, stock, private, cross):
    win = list(windows(rows, mode, h, stock))
    dates = np.array([[t['date'].toordinal() for t in w] for w in win])
    clean = np.array([not any(w[0]['date']-src.WEEK <= d <= w[-1]['date']+src.WEEK
                              for d in holidays) for w in win])
    selected = dict(no_holiday=clean,
                    complete=np.array([all(r[mode+'_full'] for r in w) for w in win]),
                    common=np.array([all(r[k] is not None for k in src.CLOCKS for r in w)
                                     for w in win]))
    price = np.array([[r[mode] for r in w] for w in win])
    qty = np.array([[r['q'] for r in w] for w in win])
    dp, dq = np.diff(np.log(price)), np.diff(np.log(qty))
    p, q = dp.sum(axis=1), dq.sum(axis=1)
    ds = np.diff(np.array([[r['smelter'] for r in w] for w in win])) if stock else None
    measurements = {'pq': (p, q)}
    if h == 2:
        measurements.update(p_leads_q=(dp[:, 0], dq[:, 1]), q_leads_p=(dq[:, 0], dp[:, 1]))
    if stock:
        s = ds.sum(axis=1)
        measurements.update(ps=(p, s), qs=(q, s))
        if h == 2:
            measurements.update(p_leads_s=(dp[:, 0], ds[:, 1]), s_leads_p=(ds[:, 0], dp[:, 1]),
                                q_leads_s=(dq[:, 0], ds[:, 1]), s_leads_q=(ds[:, 0], dq[:, 1]))
    summary = {k: robust(x, y, dates, selected) for k, (x, y) in measurements.items()}
    if stock:
        summary['increment'] = dict(positive=int((s > 0).sum()), negative=int((s < 0).sum()),
                                    unchanged=int((s == 0).sum()))
    else:
        groups, matrix = additive(dp, dq)
        summary['cross'] = groups
        for i, rr in enumerate(matrix):
            for j, z in enumerate(rr):
                cross.append(dict(mode=mode, weeks=h, p_end=i+1, q_end=j+1, contribution=z))
        summary['route'] = composition(win, p, q, 0, -1)
        if h == 2:
            summary['route_p_leads_q'] = composition(win, dp[:, 0], dq[:, 1], 1, 2)
            summary['route_q_leads_p'] = composition(win, dp[:, 1], dq[:, 0], 0, 1)
        if h == 4:
            summary['within_pooled'] = corr(dp.ravel(), dq.ravel())
            summary['clean_cross'] = additive(dp[clean], dq[clean])[0]
    for i, w in enumerate(win):
        for k, (x, y) in measurements.items():
            private.append(dict(mode=mode, weeks=h, stock_subset=stock, pair=k,
                                first=w[0]['date'], last=w[-1]['date'], x=x[i], y=y[i],
                                **{a: bool(mask[i]) for a, mask in selected.items()}))
    return summary


def compare_monthly(rows):
    q = np.array([r['sheet_month'] for r in rows])
    w = np.array([r['avg_week'] for r in rows])
    p = np.array([r['price'] for r in rows])
    cpi = np.array([r['cpi'] for r in rows])
    dq, dw, dp, real = (np.diff(np.log(v)) for v in (q, w, p, p/cpi))
    out = dict(n=len(dp), dates_per_month=[min(r['snapshots'] for r in rows),
                                         max(r['snapshots'] for r in rows)],
               monthly_to_week_means=corr(dq, dw), real_p_vs_monthly=corr(real, dq))
    idx = np.arange(len(rows))
    spans = np.column_stack([idx[:-1], idx[1:]])
    for label, y in [('monthly_sheet', dq), ('mean_week_record', dw)]:
        limits = [corr(dp[np.all(spans != i, axis=1)], y[np.all(spans != i, axis=1)]) for i in idx]
        out[label] = dict(r=corr(dp, y), rank=corr(ranks(dp), ranks(y)),
                          p_leads_q=corr(dp[:-1], y[1:]), q_leads_p=corr(y[:-1], dp[1:]),
                          omit_month=[min(limits), max(limits)])
    return out


def compute(base, book):
    q, stock, p, monthly, holidays = src.load(base, book)
    rows, counts = src.inputs(q, stock, p)
    private, cross = [], []
    results = {}
    for clock in src.CLOCKS:
        for h in PLAN['horizons']:
            for subset in [False, True]:
                label = f'{clock}_{h}' + ('_inventory' if subset else '')
                results[label] = inspect(rows, holidays, clock, h, subset, private, cross)
    detail = dict(coverage=counts, by_window=results, monthly=compare_monthly(monthly))
    tables = {'nodes.csv': rows, 'contrasts.csv': private, 'monthly.csv': monthly, 'cross.csv': cross}
    detail['time_scale'], tables['calendar_parts.csv'] = scale.compute(rows, p, windows, holidays)
    return detail, tables


def validate(r):
    check_hashes(r, FILES)
    require(r['design'] == PLAN and r['extension'] == scale.DESIGN, 'Scope')
    result = r['summary']
    counts = result['coverage']
    require(counts['first'] == PLAN['first'] and counts['last'] == PLAN['last']
            and counts['n_q'] == 111 and counts['n_s'] == 118 and counts['date_counts']['day'] == 107
            and counts['n_qsp'] == counts['n_qs'] == 91, 'Sample discrepancy')
    require(counts['gap_counts'] == {'5': 1, '6': 3, '7': 99, '8': 4, '14': 3}
            and counts['off_grid'] == 11 and counts['q_positive_gap'] == 111
            and counts['s_gap'] == 7 and counts['s_max_abs_gap'] == 1, 'Block or date change')
    tab = result['by_window']
    require(len(tab) == 18 and result['monthly']['n'] == 25, 'Expected support')
    expected = {'day': [94, 84, 66], 'past': [97, 88, 71], 'after': [95, 86, 68]}
    for clock in src.CLOCKS:
        for h, n in zip(PLAN['horizons'], expected[clock]):
            key = f'{clock}_{h}'
            full, joint = tab[key], tab[key+'_inventory']
            require(full['pq']['n'] == n and joint['pq']['n'] == joint['ps']['n'] <= n
                    and sum(joint['increment'].values()) == joint['pq']['n'], 'Joint window')
            close(sum(full['cross'].values()), full['pq']['r'])
            close(sum(full['route'].values()), full['pq']['r'])
            if h == 2:
                for k in ['p_leads_q', 'q_leads_p']:
                    close(sum(full['route_'+k].values()), full[k]['r'])
                    require(full[k]['n'] == n and joint[k]['n'] == joint['p_leads_s']['n'],
                            'Symmetric lead/lag sample')
            if h == 4:
                close(sum(full['clean_cross'].values()), full['pq']['no_holiday']['r'])
            for sub in ['', '_inventory']:
                a, b = tab[key+sub]['pq'], tab[f'day_{h}'+sub]['pq']
                require(a['common']['n'] == b['common']['n'] and
                        0 < a['no_holiday']['n'] <= a['n'] and 0 < a['complete']['n'] <= a['n'],
                        'Sensitivity support')
    extra = result['time_scale']
    cal, blocks = extra['calendar'], extra['blocks']
    for key in ('price', 'volume'):
        close(sum(cal['components'][key].values()), cal['cases']['mean_mean'][key])
        close(sum(cal['raw_timing'][key].values()), cal['cases']['mean_mean'][key])
    require(cal['regular']+cal['unmatched_gap']+1 == cal['matched']
            and all(v['n'] == 24 for v in cal['cases'].values()), 'Calendar support')
    require(len(extra['profile']) == 4 and all(
        v['left']['n'] == v['right']['n'] == 58 for v in extra['profile']), 'Common dates')
    close(extra['profile'][0]['all']['price'], tab['day_2']['p_leads_q']['r'])
    close(extra['profile'][0]['all']['volume'], tab['day_2']['q_leads_p']['r'])
    require(all(v['n'] == 26 for v in blocks['cases'].values())
            and blocks['segments'] <= blocks['disjoint'] < 26, 'Aggregation windows')
    return result


def run(base, book, out):
    sig = fingerprints(FILES)
    summary, tables = compute(base, book)
    record = dict(design=PLAN, extension=scale.DESIGN, sha256_lf=sig, summary=summary)
    validate(record)
    return finish(private_directory(out), record, tables)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['base', 'book', 'out']:
        parser.add_argument('--'+key, type=Path)
    args = parser.parse_args()
    require(bool(args.base) == bool(args.book) == bool(args.out), 'Provide all local paths or none')
    report = run(args.base, args.book, args.out) if args.base else read(OUT)
    checked = validate(report)
    print(checked['coverage'])
    print(checked['by_window']['day_1']['pq'])
