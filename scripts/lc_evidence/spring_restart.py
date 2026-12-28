"""Two Lunar New Year windows, historical plans, output and quotes. No policy change."""
import argparse
from calendar import monthrange
from datetime import date, timedelta
from math import log
from pathlib import Path
import re
import subprocess

import numpy as np

from . import dispatch_spring_calendar as signed
from .record import ROOT, VERIFY, digest, mapped, read, require, rows, write_json

CAT = ROOT/'data/catalog/20261228_spring'
SCHEDULE = CAT.parent/'20261228_scheduling/sources.csv'
REF = VERIFY/'lc_evidence_dispatch_signal_20261228.json'
MARKET = VERIFY/'lc_evidence_dispatch_attribution_20261228.json'
DATES = (('2025-01-28', '2025-02-04'), ('2026-02-15', '2026-02-23'))
ROUTES = ('sc', 'mica', 'salt', 'recycle')
SOURCES = [CAT/'sources.csv', CAT/'reports.csv', CAT/'unavailable.csv',
           SCHEDULE, REF, MARKET, signed.PLAN, signed.STOCK]
CALENDAR = (0., .1, .25, .5, 1.)


def previous(m):
    return (date.fromisoformat(m+'-01')-timedelta(days=1)).isoformat()[:7]


def days(m):
    return monthrange(*map(int, m.split('-')))[1]


def holiday(m):
    start = date.fromisoformat(m+'-01')
    end = start+timedelta(days=days(m)-1)
    return sum(max(0, (min(date.fromisoformat(b), end) -
                       max(date.fromisoformat(a), start)).days+1) for a, b in DATES)


def calendar_change(dates, exposure=0.):
    """Monthly total at constant daily intensity, no workday assumptions."""
    require(0 <= exposure <= 1, 'Invalid exposure')
    def available(m):
        return days(m)-exposure*holiday(m)
    return np.array([100*log(available(m)/available(previous(m))) for m in dates])


def cov(x, y):
    return float(np.mean((x-x.mean())*(y-y.mean())))


def rmse(x):
    return float(np.sqrt(np.mean(x*x)))


def influence(x, y):
    values = [cov(np.delete(x, k), np.delete(y, k)) for k in range(len(x))]
    return dict(cov=cov(x, y), lo=min(values), hi=max(values), positive=sum(u > 1e-6 for u in values))


def interval_cov(lo, hi, basis):
    """Keep the price series fixed and range over the measured plan intervals."""
    w = basis-basis.mean()
    return [float(f(lo*w, hi*w).mean()) for f in (np.minimum, np.maximum)]


def check_sources(study, cache):
    docs = {}
    for k, row in mapped(rows(CAT/'sources.csv'), 'id').items():
        loc = cache/(k+'.'+row['format'])
        meta = read(loc.with_suffix('.json'))
        require(meta['url'] == row['url'] and meta['status'] == 200 and
                digest(loc) == row['sha256'] == meta['sha256'], 'Source mismatch '+k)
        docs[k] = loc
    prior = mapped(rows(SCHEDULE), 'id')
    for t in ('202412', '202501', '202502', '202503', '202512', '202601', '202602', '202603'):
        k = 'lc'+t
        docs[k] = cache.parent.parent/'sources'/(k+'.html')
        require(digest(docs[k]) == prior[k]['sha256'], 'Original monthly archive '+t)
    lib = study/'产业研报'
    index = mapped(rows(lib/'产业研报本地索引_20261227.csv'), '编号')
    for row in rows(CAT/'reports.csv'):
        k = row['id']
        docs[k] = lib/index[k]['本地相对路径']
        require(digest(docs[k]) == row['sha256'] == index[k]['SHA256'], 'Report mismatch '+k)
    return docs


def extract(docs, k, page=None):
    f = docs[k]
    if f.suffix.lower() == '.pdf':
        require(page is not None, 'Specify physical page')
        text = subprocess.check_output(['pdftotext', '-f', str(page), '-l', str(page),
                                        '-enc', 'UTF-8', str(f), '-']).decode('utf8')
    else:
        from bs4 import BeautifulSoup
        raw = f.read_bytes()
        try:
            x = raw.decode('utf8')
        except UnicodeDecodeError:
            x = raw.decode('gb18030')
        text = BeautifulSoup(x, 'html.parser').get_text(' ', strip=True)
    return re.sub(r'\s+', '', text)


def matched(text, pattern):
    found = re.search(pattern, text)
    require(found is not None, 'Missing expected source passage: '+pattern)
    return np.array([float(u) for u in found.groups()])


def weekly(docs):
    def one(k, pattern, page=None):
        return matched(extract(docs, k, page), pattern)[0]

    def detail(k, page, dt):
        pat = dt+r'当周碳酸锂产量(\d+)吨，周环比([+-]\d+)吨'
        for name in ('辉石', '云母', '盐湖', '回收料'):
            pat += r'.{0,32}?'+name+r'([+-]\d+)至(\d+)吨'
        a = matched(extract(docs, k, page), pat)
        require(a[0] == a[3::2].sum() and a[1] == a[2::2].sum(), 'Weekly route accounting '+k)
        return a

    def rate(a, b):
        return 100*(b/a-1)

    first = one('sina25', r'碳酸锂周度产量(\d+)吨')
    f13 = detail('feb25h', 7, '2月13日')
    f20 = detail('h25', 6, '2月20日')
    f27 = one('wk0227', r'上周碳酸锂产量环比.{0,26}吨至(\d+)吨')
    m6 = detail('mar25h', 6, '3月6日')
    m20 = detail('mar25wk', 6, '3月20日')
    require(f13[0]-f13[1] == first and f20[0]-f20[1] == f13[0] and
            np.array_equal(f13[3::2]+f20[2::2], f20[3::2]) and m6[0]-m6[1] == f27,
            'Cross-check adjacent 2025 reports')
    shares = (f13[2::2]+f20[2::2])/(f20[0]-first)
    jan = one('F185', r'1月29日，SMM国内碳酸锂周度产量报(\d+)吨', 4)
    feb5 = one('F193', r'2月5日，SMM国内碳酸锂周度产量报(\d+)吨', 4)
    route = detail('F196', 9, '2月5日')
    require(route[0] == feb5 and feb5-jan == route[1], 'Same week in two reports')
    f12, f26, m5 = [one(k, dt+r'，SMM国内碳酸锂周度产量报(\d+)吨', 4)
                    for k, dt in [('wk26', '2月12日'), ('feb26min', '2月26日'), ('min26', '3月5日')]]
    m12 = one('wk0312', r'3月12日，碳酸锂周度产量为(\d+)实物吨')
    m19 = detail('h2', 9, '3月19日')
    require(m19[0]-m19[1] == m12 and round(rate(f12, f26), 1) == 8.1, '2026 adjacent week checks')
    # No Feb 19 observation or artificial holiday trough.
    return dict(y2025=dict(low_to_feb20_pct=rate(first, f20[0]), feb20_to_mar6_pct=rate(f20[0], m6[0]),
                           mar6_to_mar20_pct=rate(m6[0], m20[0]),
                           rebound_mix=dict(zip(ROUTES, shares, strict=True))),
                y2026=dict(jan29_to_feb12_pct=rate(jan, f12), feb12_to_feb26_pct=rate(f12, f26),
                           feb26_to_mar5_pct=rate(f26, m5), mar5_to_mar12_pct=rate(m5, m12),
                           mar12_to_mar19_pct=rate(m12, m19[0]), feb12_to_mar19_pct=rate(f12, m19[0]),
                           feb19_observed=False))


def paired_months(docs, plans):
    # Old and expanded Feb output must each be matched to its own March plan.
    page = extract(docs, 'lc202502')
    feb = matched(page, r'2月中国碳酸锂产量（68厂家，83基地）为([\d.]+)万吨.{0,60}78基地）为([\d.]+)w吨')
    mar = matched(page, r'3月中国碳酸锂调研排产（68厂家，83基地）为([\d.]+)万吨.{0,60}78基地）为([\d.]+)w吨')
    np.testing.assert_allclose([feb[0]*10000, mar[0]*10000],
                               [float(plans['2025-02']['reported']), float(plans['2025-03']['planned'])])
    return dict(old_march_pct=100*(mar[1]/feb[1]-1), new_march_pct=100*(mar[0]/feb[0]-1),
                old_feb_pct=100*(feb[1]*10000/float(plans['2025-02']['prior'])-1),
                new_feb_pct=100*(feb[0]*10000/float(plans['2025-02']['prior'])-1))


def get_panel(study, plans):
    from . import dispatch_signal_release as sig
    root, base = study/'交付与货权_20261227', study/'交付与存量_20261226'
    days_ = tuple(sig.m.advance.DAYS)
    truth, market, accounts = sig.m.inputs(base, root)
    clock = sig.m.clock.observed(base)
    prior, _ = sig.history.series(base, truth, clock)
    require(sig.intent.NAMES[0] == 'p_basis' and sig.intent.NAMES[4] == 'q_plan'
            and len(days_) == 22, 'Same inherited signal dates and labels as #695')
    y = np.column_stack([clock['plan'], prior, truth[:, 1], truth[:, 0]])*100
    low, high = [], []
    for m, row in zip(days_, y, strict=True):
        p = plans[m]
        h, q, h0, q0, actual = [float(p[k]) for k in ('planned', 'prior', 'plan_half', 'prior_half', 'reported')]
        np.testing.assert_allclose(row[[0, 2]], [100*log(h/q), 100*log(actual/q)], atol=1e-9)
        low.append(100*log((h-h0)/(q+q0)))
        high.append(100*log((h+h0)/(q-q0)))
    models = {a: 100*np.column_stack([z[:, 4], z[:, 0], market[a][:, 1], market[a][:, 0]])
              for a, z in accounts.items()}
    return (np.array(days_), y, models, np.array(low), np.array(high), clock['expanded'])


def calendar_test(y, model, h, q1):
    g, b, q, p = y.T
    d, db, dq, dp = model.T
    resid = g-d-h
    return dict(plan_rmse=rmse(resid), q1_rmse=rmse(resid[q1]), rest_rmse=rmse(resid[~q1]),
                output_rmse=rmse(q-dq-h), q1_output_rmse=rmse((q-dq-h)[q1]),
                plan_cov_without_calendar=cov(g-h, b), plan_cov_with_calendar_D=cov(d+h, db),
                output_cov_without_calendar=cov(q-h, p), output_cov_with_calendar_D=cov(dq+h, dp))


def account(dates, y, models, low, high, expanded):
    g, b, q, p = y.T
    d, db, dq, dp = models['D'].T
    h = calendar_change(dates)
    q1 = np.array([m[5:] <= '03' for m in dates])
    panel = {}
    masks = dict(all=np.ones(len(g), dtype=bool), regular=~expanded, q1=q1, rest=~q1,
                 no_2025_q1=~(q1 & (dates < '2026-01')), no_2026_q1=~(q1 & (dates >= '2026-01')),
                 no_2026_feb_mar=~np.isin(dates, ['2026-02', '2026-03']))
    for name, idx in masks.items():
        panel[name] = dict(n=int(idx.sum()),
                           plan_monthly=influence(g[idx], b[idx]),
                           plan_daily=influence((g-h)[idx], b[idx]),
                           monthly_precision=interval_cov(low[idx], high[idx], b[idx]),
                           daily_precision=interval_cov((low-h)[idx], (high-h)[idx], b[idx]),
                           day_component=cov(h[idx], b[idx]),
                           model_plan=cov(d[idx], db[idx]), model_output=cov(dq[idx], dp[idx]),
                           output_monthly=influence(q[idx], p[idx]),
                           output_daily=influence((q-h)[idx], p[idx]),
                           plan_sd=float(g[idx].std()), plan_sd_daily=float((g-h)[idx].std()))
    impacts = {key: calendar_test(y, models['D'], delta, q1)
               for key, delta in [('original', np.zeros(len(g)))] +
               [(str(x), calendar_change(dates, x)) for x in CALENDAR]}
    errors = {}
    for key, z in models.items():
        x = g-z[:, 0]
        gain = (x*x-(x-h)**2)
        errors[key] = dict(raw=rmse(x), monthly_to_daily=rmse(x-h),
                           q1_squared_share=float(x[q1]@x[q1]/(x@x)),
                           q1_mean_squared_gain=float(gain[q1].mean()),
                           rest_mean_squared_gain=float(gain[~q1].mean()),
                           raw_cov=cov(z[:, 0], z[:, 1]))
    pair = np.isin(dates, ['2026-02', '2026-03'])
    a = np.array([m == '2025-02' for m in dates])
    # 31 -> 28 days, both months contain four days of holiday. With a common
    # nonnegative shutdown share, Feb/Jan effective-day ratio is largest at zero.
    gap = float((low-d-h)[a].item())
    # With the CNY exposure confined to Feb 2026, the two calendar terms cancel.
    # Even a freely chosen size cannot affect this sum under the bridge.
    lower = float((low-d)[pair].sum())
    upper = float((high-d)[pair].sum())
    floor = max(lower, -upper, 0.)/2
    return dict(samples=panel, bridges=impacts, arms=errors,
                bounds=dict(feb25_plan_gap_min=gap, feb_mar26_plan_gap=[lower, upper],
                            feb_mar26_rmse_min=floor, feb_mar26_output_gap=float((q-dq)[pair].sum())))


def route_check(dates, prices, q):
    require(len(dates) == len(q), 'Same roster')
    out = {}
    for year in ('2025', '2026'):
        rows_ = [prices[m] for m in [str(int(year)-1)+'-12', year+'-01', year+'-02', year+'-03']]
        levels = np.array([[float(r[k]) for k in ROUTES] for r in rows_])
        np.testing.assert_array_equal(levels[:, :3].sum(axis=1), [float(r['q']) for r in rows_])
        require((levels > 0).all(), 'Positive process output')
        dates_ = [year+'-0'+str(i) for i in range(1, 4)]
        x = q[np.isin(dates, dates_)]
        compare = np.diff(np.log(levels.sum(axis=1)))*100
        cal = calendar_change(dates_)
        daily = levels/np.array([31, 31, 28, 31])[:, None]
        low = 1 if year == '2025' else 2
        loss = levels[low-1]-levels[low]
        rise = levels[low+1]-levels[low]
        out[year] = dict(source=[r['q_source'] for r in rows_],
                         same_direction_total=int(((compare*x) > 0).sum()),
                         same_direction_daily=int((((compare-cal)*(x-cal)) > 0).sum()),
                         trough_month=low, spodumene_drop_share=float(loss[0]/loss.sum()),
                         spodumene_recovery_share=float(rise[0]/rise.sum()),
                         primary_mar_vs_dec_pct=100*(daily[-1, :3].sum()/daily[0, :3].sum()-1),
                         all_routes_mar_vs_dec_pct=100*(daily[-1].sum()/daily[0].sum()-1),
                         steel_mar_vs_dec_pct=100*float(np.expm1(x.sum()/100)),
                         mar_daily_growth_pct=100*float(np.expm1((x[-1]-cal[-1])/100)),
                         mar_over_feb_route_daily_up=int((daily[3] > daily[2]).sum()))
    return out


def annual_disclosures(docs):
    for k, line in [('holiday25gov', r'春节：1月28日.{0,24}2月4日.{0,25}共8天'),
                    ('holiday26gov', r'春节：2月15日.{0,24}23日.{0,25}共9天')]:
        require(re.search(line, extract(docs, k)), 'Calendar range from government notice')
    require('自2026年1月14日至2月28日' in extract(docs, 'lfp1', 1) and
            '于2026年2月24日全面恢复生产' in extract(docs, 'lfp1done', 1), 'Dated LFP outage')
    require('3月26日当周' in extract(docs, 'h1', 8) and '2026年3月6日' in extract(docs, 'h1', 1),
            'Retain date conflict, never use this weekly value')
    start = date(2026, 1, 14)
    return dict(downstream_only=True, planned_calendar_days=(date(2026, 3, 1)-start).days,
                days_to_reopen=(date(2026, 2, 24)-start).days)


def fingerprints():
    return {p.relative_to(ROOT).as_posix(): digest(p, True) for p in SOURCES}


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(float(x), 7) if isinstance(x, (float, np.floating)) else x


def project(study, cache):
    docs = check_sources(study, cache)
    plans, prices = signed.sources(study, 'A')
    require((plans, prices) == signed.sources(study, 'B'), 'Both signed archives match')
    months = paired_months(docs, plans)
    evidence = dict(weekly=weekly(docs), disclosures=annual_disclosures(docs),
                    expansion=dict(february_flip=bool(months['old_feb_pct'] < 0 < months['new_feb_pct']),
                                   march_above_20_both=bool(min(months['old_march_pct'], months['new_march_pct']) > 20),
                                   march_difference_pp=months['new_march_pct']-months['old_march_pct']))
    panel = get_panel(study, plans)
    dates, y = panel[:2]
    return rounded(dict(sha256_lf=fingerprints(), evidence=evidence,
                        production=route_check(dates, prices, y[:, 2]), **account(*panel)))


def verify(result):
    require(result['sha256_lf'] == fingerprints(), 'Input changed')
    for name, length in [('sources', 32), ('reports', 3), ('unavailable', 12)]:
        items = mapped(rows(CAT/(name+'.csv')), 'id')
        require(len(items) == length, 'Completeness '+name)
        if name != 'unavailable':
            require(len({row['sha256'] for row in items.values()}) == length and
                    all(len(bytes.fromhex(r['sha256'])) == 32 for r in items.values()), 'Source digests')
    signal, price = read(REF), read(MARKET)
    for group in ('all', 'regular'):
        v = result['samples'][group]
        for key, role in [('observed', 'plan_monthly'), ('dispatch', 'model_plan')]:
            val = v[role]['cov'] if key == 'observed' else v[role]
            require(abs(val-10000*signal['panels'][group]['moments'][key]['cov']) < 2.e-5,
                    'Reconcile prior basis covariance #695')
    base = result['samples']['all']
    require(abs(base['output_monthly']['cov']-10000*price['observed']['steel']['total']) < 2.e-5 and
            abs(base['model_output']-10000*price['panels']['D']['groups']['total']) < 2.e-5,
            'Reconcile real price and production #678')
    for panel in result['samples'].values():
        require(abs(panel['plan_monthly']['cov']-panel['day_component']-panel['plan_daily']['cov']) < 1.e-6,
                'Calendar identity')
        for k in ('daily', 'monthly'):
            lo, hi = panel[k+'_precision']
            require(lo <= panel['plan_'+k]['cov'] <= hi, 'Rounding bounds')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if not any(vars(args).values()):
        verify(read(CAT/'summary.json'))
        print('Public consistency checks only')
        return
    require(all(vars(args).values()) and not args.out.resolve().is_relative_to(ROOT)
            and not args.out.exists(), 'Supply study, cache and fresh external output')
    result = project(args.study.resolve(), args.cache.resolve())
    verify(result)
    write_json(args.out, result)
    print('Private archive and evidence checks complete')


if __name__ == '__main__':
    main()
