"""Post-hoc timing and dispersion checks. No estimation, calibration or new policy."""
import argparse
from calendar import monthrange
from datetime import date
from math import log
from pathlib import Path

import numpy as np

from . import dispatch_spring_calendar as signed, dispatch_spread_range as ranges
from .record import ROOT, VERIFY, digest, mapped, months, read, require, rows, write_json

CAT = ROOT / 'data/catalog/20261228_scheduling'
SPREAD = VERIFY / 'lc_evidence_dispatch_spread_20261228.json'
REVIEW = VERIFY / 'lc_evidence_survey_review_20261227.json'
ARMS = ('D', 'S', 'A', 'A0')


def following(m):
    y, k = map(int, m.split('-'))
    return f'{y + k // 12:04}-{k % 12 + 1:02}'


def day_adjust(m):
    def days(s):
        return monthrange(*map(int, s.split('-')))[1]
    return 100 * log(days(m) / days(following(m)))


def assoc(a, b):
    """Leave one pair out. Descriptive, not a standard error."""
    x, y = np.asarray(a), np.asarray(b)
    require(x.ndim == 1 and x.shape == y.shape and np.isfinite([x, y]).all(), 'Aligned finite pairs')
    out = dict(n=len(x), same=int(((x * y) > 0).sum()), zero=int(((x * y) == 0).sum()))
    if len(x) < 5:
        return out

    def corr(u, v):
        if np.ptp(u) and np.ptp(v):
            return float(np.corrcoef(u, v)[0, 1])
        return None

    loo = [corr(np.delete(x, i), np.delete(y, i)) for i in range(len(x))]
    out['r'] = corr(x, y)
    if None not in loo:
        out['leave_one_out'] = [min(loo), max(loo)]
    return out


def partial_calendar(x, y, adjustment):
    """Descriptive correlation after removing one shared calendar regressor."""
    if len(x) < 5:
        return None
    design = np.column_stack([np.ones(len(x)), adjustment])
    if np.linalg.matrix_rank(design) != 2:
        return None
    z = np.column_stack([x, y])
    residual = z-design@np.linalg.lstsq(design, z, rcond=None)[0]
    if min(residual.std(axis=0)) < 1e-10:
        return None
    return float(np.corrcoef(residual.T)[0, 1])


def weekly(study, lc):
    def load(stem):
        f = '10_surveys/'+stem+'.csv'
        a, b = [rows(study/'数据归档_20261227'/('归档'+v)/f, read(REVIEW)['files'][f]) for v in 'AB']
        require(a == b, 'Identical signed weekly inputs')
        return a

    routes = load('双工艺同日对照')
    paired = [r for r in routes if r['证据'] == '均为正文']
    require(len(mapped(routes, '统计日')) == 19 and len(paired) == 18, 'Exclude restricted article')
    margin = {(r['统计日'], r['工艺']): r for r in load('分工艺即期成本利润')}
    stamps, opposite = [], []
    for r in paired:
        day = r['统计日']
        pair = [margin[day, '锂'+k] for k in ('辉石', '云母')]
        for k, row in zip(('辉石', '云母'), pair, strict=True):
            require('正文' in row['证据'] and row['来源'] == r[k+'来源']
                    and float(r[k+'利润']) == float(row['利润元每吨']), 'Same text, route and day')
        stamps.append(max(x['发布时点'][:10] for x in pair))
        opposite.append(float(r['辉石利润']) > 0 > float(r['云母利润']))
    observed = []
    for row in lc.values():
        # A paired observation must predate both the target month and the announcement.
        cutoff = min(row['发布时点'][:10], row['下月']+'-01')
        ok = [i for i, stamp in enumerate(stamps) if stamp < cutoff]
        if ok:
            observed.append(opposite[max(ok, key=lambda i: paired[i]['统计日'])])
    traders = load('贸易商锂矿周库存')
    fractions = [float(r['可售万吨']) / float(r['现货万吨']) for r in traders]
    require(len(mapped(traders, '统计日')) == 26 and all(0 <= v <= 1 for v in fractions),
            'Physical merchant ore, not plant stocks or LCE')
    return dict(verified=len(paired), positive_spodumene_negative_mica=sum(opposite),
                available_months=len(observed), opposite_before_cutoff=sum(observed),
                trader_weeks=len(traders), available_less_than_physical=sum(v < 1 for v in fractions))


def load_pair(study, stem):
    f = '10_surveys/' + stem + '.csv'
    editions = [mapped(rows(study / '数据归档_20261227' / ('归档' + v) / f,
                            read(REVIEW)['files'][f]), '统计月') for v in 'AB']
    require(editions[0] == editions[1] and list(editions[0]) == months('2026-01', '2026-11'),
            'Same archive, all eleven issues')
    return editions[0]


def compare_inputs(study, ledger, plans):
    lc = load_pair(study, '碳酸锂产量与排产')
    lfp = load_pair(study, '磷酸铁锂产量与计划')
    ore = load_pair(study, '外采矿盐厂月库存')
    for name, table in [('lc', lc), ('lfp', lfp), ('ore', ore)]:
        for t, r in table.items():
            entry = ledger[name + t.replace('-', '')]
            require(r['发布时点'] == entry['published'] and r['来源'] == entry['url'],
                    'Survey source and publication match')
            if name != 'ore':
                require(r['下月'] == following(t), 'One month plan')
            if name == 'lc' and t <= '2026-06':
                require(float(r['调研产量吨']) == float(plans[t]['reported']) and
                        float(r['下月计划吨']) == float(plans[following(t)]['planned']),
                        'Overlap with signed production schedule')
    require([x['样本家数'] for x in ore.values()] == ['17']*2 + ['18']*3 + ['19']*6
            and not ore['2026-06']['合计万吨'] and ore['2026-06']['户均万吨'],
            'No reconstruction of June levels or splice across panels')

    def movement(table):
        return np.array([100*log(float(r['下月计划吨'])/float(r['调研产量吨'])) for r in table.values()])

    def ordered(table, strict_date):
        k = 10 if strict_date else 16
        return np.array([table[t]['发布时点'][:k] < lc[t]['发布时点'][:k] for t in lc])

    x, y = movement(lfp), movement(lc)
    adj = np.array([day_adjust(t) for t in lc])
    early = np.array([lc[t]['发布时点'][:10] < following(t)+'-01' for t in lc])
    non_q1 = np.array([following(t)[5:] > '03' for t in lc])
    first = ordered(lfp, True)
    out = {}
    for label, mask in [('all', np.ones(len(x), bool)), ('after_q1', non_q1),
                        ('earlier_time', ordered(lfp, False)), ('earlier_date', first),
                        ('earlier_date_after_q1', first & non_q1), ('earlier_and_pre_month', first & early)]:
        out[label] = {unit: assoc((x+d)[mask], (y+d)[mask]) for unit, d in [('monthly', 0), ('daily', adj)]}
        out[label]['partial_calendar'] = partial_calendar(x[mask], y[mask], adj[mask])
    # Lag the downstream bulletin one issue. No current output or plan from t
    # appears on the predictor side. It is a dated proxy, not an order book.
    lag_ok = np.array([lfp[prev]['发布时点'][:10] < min(lc[t]['发布时点'][:10], following(t)+'-01')
                       for prev, t in zip(list(lc)[:-1], list(lc)[1:], strict=True)])
    for label, mask in [('lag', lag_ok), ('lag_after_q1', lag_ok & non_q1[1:])]:
        out[label] = {unit: assoc((x+d)[:-1][mask], (y+d)[1:][mask])
                      for unit, d in [('monthly', 0), ('daily', adj)]}
    out['weekly'] = weekly(study, lc)
    # Change in purchased ore at sampled plants, no re-scaling to lithium carbonate.
    # Require adjacent reports with stable sample counts and physical total levels.
    keys = list(ore)
    z, idx = [], []
    for i, t in enumerate(keys[1:], 1):
        prev, now = ore[keys[i-1]], ore[t]
        if prev['样本家数'] == now['样本家数'] and prev['合计万吨'] and now['合计万吨']:
            z.append(100*log(float(now['合计万吨'])/float(prev['合计万吨'])))
            idx.append(i)
    out['ore'] = {'comparable_pairs': len(idx), 'earlier_date': int(ordered(ore, True)[idx].sum()),
                  'earlier_time': int(ordered(ore, False)[idx].sum()),
                  'monthly': assoc(z, y[idx]), 'daily': assoc(z, (y+adj)[idx])}
    return out


def breakdown(y, mask):
    centered = (y-y.mean())**2
    return dict(sd=float(y[mask].std()), share=float(centered[mask].sum()/centered.sum()))


def envelopes(samples):
    return {a: np.asarray([(z[:, 2].min(), z[:, 2].max()) for z in samples[a]]) for a in ARMS}


def split(y, low, high, adjustment, error, masks, saved):
    result = {}
    for label, mask in masks.items():
        model = {}
        for a in ARMS:
            require(saved[a].shape == (22, 2), 'Paired #688 extrema')
            model[a] = 100 * ranges.bounds(*saved[a][mask].T)[1]
        result[label] = dict(n=int(mask.sum()), monthly=breakdown(y, mask),
                             rounding_bounds=[100*v for v in ranges.bounds(low[mask], high[mask])],
                             daily=breakdown(y+adjustment, mask), model_outer_sd=model,
                             next_error_sd=float(error[mask].std()),
                             actual_sd=float((error+y)[mask].std()),
                             actual_daily_sd=float((error+y+adjustment)[mask].std()))
    return result


def verify_sources(study, snapshots):
    ledger = mapped(rows(CAT/'sources.csv'), 'id')
    reports = mapped(rows(CAT/'reports.csv'), 'id')
    for item in ledger.values():
        k = item['id']
        file = snapshots/(k+'.'+item['format'])
        meta = read(snapshots/(k+'.json'))
        require(meta['status'] == 200 and meta['url'] == item['url'] and
                digest(file) == item['sha256'] == meta['sha256'], 'Source mismatch '+k)
    lib = study/'产业研报'
    index = mapped(rows(lib/'产业研报本地索引_20261227.csv'), '编号')
    for k, item in reports.items():
        require(digest(lib/index[k]['本地相对路径']) == item['sha256'] == index[k]['SHA256'],
                'Report mismatch '+k)
    return ledger


def analyze(study, ledger, samples):
    from . import dispatch_spread_release as old
    bulletin = old.bulletin
    saved = envelopes(samples)
    book = read(signed.BOOK)
    dates = tuple(t for t in months(*book['months']) if t != book['exclude'])
    plans, prices = signed.sources(study, 'A')
    require((plans, prices) == signed.sources(study, 'B'), 'Same two signed input editions')
    series = bulletin.forward.load(study, 'A', dates)
    lo, hi = bulletin.load(study, 'A', dates)
    for a, b in zip((lo, hi), bulletin.load(study, 'B', dates), strict=True):
        np.testing.assert_array_equal(a, b)
    q, schedule = series['q'], series['next_plan']
    y = 100*np.log(schedule/q)
    actual, delays = [], []
    for t in dates:
        u = following(t)
        p = plans[u]
        src = ledger['lc'+t.replace('-', '')]
        require(p['forecast'] == src['published'] and p['plan_source'] == src['url']
                and prices[t]['day'] < p['forecast'][:10] and p['forecast'] < p['release'],
                'Matched survey and earlier market snapshot')
        delays.append((date.fromisoformat(p['forecast'][:10])-date.fromisoformat(u+'-01')).days)
        actual.append(float(p['reported']))
    error = 100*np.log(np.asarray(actual)/schedule)
    np.testing.assert_allclose(y+error, 100*np.log(np.asarray(actual)/q), atol=1e-11)
    adj = np.array([day_adjust(t) for t in dates])
    target = np.array([int(following(t)[5:]) for t in dates])
    first = target <= 3
    masks = dict(all=np.ones(22, bool), q1=first, other=~first, march=target == 3,
                 regular=series['regular'], regular_q1=first & series['regular'],
                 regular_other=~first & series['regular'])
    groups = split(y, lo[:, 2], hi[:, 2], adj, error, masks, saved)
    require(dates == old.f.titles.DAYS, 'Original address order for all model draws')
    endings = [old.draw.window(t) for t in dates]
    for key, mask in masks.items():
        idx = np.flatnonzero(mask)
        groups[key]['shared_clock_sd'] = {
            a: min(groups[key]['model_outer_sd'][a],
                   100*old.clock.envelope([samples[a][i][:, 2] for i in idx], [endings[i] for i in idx]))
            for a in ARMS}
    revision = 100*np.log(schedule/series['current_plan'])
    previous_miss = 100*np.log(q/series['current_plan'])
    np.testing.assert_allclose(revision, y+previous_miss, atol=1.e-10)
    for label, mask in masks.items():
        groups[label]['adjacent_plans'] = breakdown(revision, mask)
        groups[label]['adjacent_plans_daily'] = breakdown(revision+adj, mask)
        groups[label]['inherited_error_sd'] = float(previous_miss[mask].std())
    prior = read(SPREAD)['groups']
    for key in ('all', 'regular'):
        reference = prior[key]
        np.testing.assert_allclose(groups[key]['monthly']['sd'], 100*reference['observed']['monthly'][2]['sd'])
        for a in ARMS:
            np.testing.assert_allclose(groups[key]['shared_clock_sd'][a],
                                       100*reference['panels'][a]['sd'][2]['max_calendar'], atol=1e-10)
            np.testing.assert_allclose(groups[key]['model_outer_sd'][a],
                                       100*reference['panels'][a]['sd'][2]['max_any'], atol=1e-10)
    windows = {}
    for month in range(1, 13):
        mask = (target-month) % 12 < 3
        windows[str(month)] = dict(n=int(mask.sum()), monthly=breakdown(y, mask)['share'],
                                   daily=breakdown(y+adj, mask)['share'])
    signals = {}
    for key in ('basis', 'basis_settle', 'dp_nominal'):
        signal = np.array([float(prices[t][key]) for t in dates])
        signals[key] = {k: dict(monthly=assoc(signal[masks[k]], y[masks[k]]),
                                daily=assoc(signal[masks[k]], (y+adj)[masks[k]]))
                        for k in ('all', 'other', 'regular_other')}
    return dict(n_before_start=int(sum(x < 0 for x in delays)),
                n_on_start=int(sum(x == 0 for x in delays)), latest_day=max(delays)+1,
                groups=groups, three_month_windows_by_first_month=windows, prices=signals,
                paired_surveys=compare_inputs(study, ledger, plans),
                sha256_lf={p.name: digest(p, True) for p in
                           (SPREAD, REVIEW, signed.BOOK, signed.PLAN, signed.STOCK,
                            CAT/'reports.csv', CAT/'sources.csv')})


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    return round(obj, 7) if isinstance(obj, float) else obj


def verify(out):
    for name, value in out['sha256_lf'].items():
        sources = [p for p in (SPREAD, REVIEW, signed.BOOK, signed.PLAN, signed.STOCK,
                               CAT/'reports.csv', CAT/'sources.csv') if p.name == name]
        require(len(sources) == 1 and digest(sources[0], True) == value, 'Input changed '+name)
    require(len(out['sha256_lf']) == 7, 'All provenance references')
    for name, n in [('reports', 15), ('sources', 65)]:
        listing = mapped(rows(CAT/(name+'.csv')), 'id')
        require(len(listing) == n and len({r['sha256'] for r in listing.values()}) == n, 'Distinct files')
        for item in listing.values():
            require(len(bytes.fromhex(item['sha256'])) == 32, 'SHA256')
    g = out['groups']
    require([g[k]['n'] for k in ('all', 'q1', 'other', 'march', 'regular')] == [22, 6, 16, 2, 18],
            'Original market sample')
    for k in ('monthly', 'daily'):
        require(abs(g['q1'][k]['share']+g['other'][k]['share']-1) < 1e-6, 'Share partition')
    for p in g.values():
        require(all(0 <= p['shared_clock_sd'][a] <= p['model_outer_sd'][a] for a in ARMS),
                'Calendar bounds cannot exceed unrestricted outer bounds')
        require(p['rounding_bounds'][0] <= p['monthly']['sd'] <= p['rounding_bounds'][1]
                and set(p['model_outer_sd']) == set(ARMS), 'Dispersion comparison')
    for k in ('all', 'regular'):
        for a in ARMS:
            block = read(SPREAD)['groups'][k]
            for measure, column in [('monthly', 2), ('daily', 2), ('adjacent_plans', 1)]:
                freq = 'daily' if measure == 'daily' else 'monthly'
                require(abs(g[k][measure]['sd']-100*block['observed'][freq][column]['sd']) < 1e-6,
                        'Reconcile observed dispersion with #688')
            for field, metric in [('model_outer_sd', 'max_any'), ('shared_clock_sd', 'max_calendar')]:
                top = block['panels'][a]['sd'][2][metric]
                require(abs(g[k][field][a]-100*top) < 1e-6, 'Reconcile model bounds with #688')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path)
    parser.add_argument('--snapshots', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if all(x is None for x in vars(args).values()):
        verify(read(CAT/'summary.json'))
        print('Public checks only; no private data read')
        return
    require(all(vars(args).values()), 'Supply study, snapshots and fresh output outside the repository')
    study = args.study.resolve()
    require(not args.out.resolve().is_relative_to(ROOT) and not args.out.exists(), 'Use new external file')
    ledger = verify_sources(study, args.snapshots)
    from . import dispatch_spread_release as old
    samples = old.archive.gather(study/'交付与存量_20261226', study/'交付与货权_20261227')
    result = rounded(analyze(study, ledger, samples))
    verify(result)
    write_json(args.out, result)
    print('Private checks complete; aggregate summary saved')


if __name__ == '__main__':
    main()
