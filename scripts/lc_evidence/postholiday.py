"""Historical price/output diagnostics. No refit, policy edits or export of licensed rows."""
import argparse
from itertools import combinations
from math import log
from pathlib import Path
import re

import numpy as np

from . import spring_restart as sr
from .record import ROOT, VERIFY, digest, mapped, read, require, rows, write_json

CAT = ROOT/'data/catalog/20261228_price_output'
ROUTE = VERIFY/'lc_evidence_emp_routes_20261225.json'
ORE = VERIFY/'lc_evidence_emp_ore_20261225.json'
DEMAND = VERIFY/'lc_evidence_live_demand_20261225.json'
ROUTES = ('sc', 'mica', 'salt')
FLAGS = ('maintenance', 'orders', 'feed', 'restart', 'new_line', 'switch')
cov, prev = sr.cov, sr.previous
PUBLIC = [CAT/f for f in ('events.csv', 'sources.csv', 'reports.csv')] + [
    sr.SCHEDULE, sr.REF, sr.MARKET, sr.signed.PLAN, sr.signed.STOCK, ROUTE, DEMAND, ORE,
    ROOT/'references/lc_evidence_quote_split_20261225.json',
    ROOT/'references/lc_evidence_late_overlap_20261225.json']


def ledger():
    records = mapped(rows(CAT/'events.csv'), 'month')
    reports = mapped(rows(CAT/'reports.csv'), 'id')
    refs = mapped(rows(CAT/'sources.csv'), 'id')
    available = set(reports) | set(refs)
    surveys = mapped(rows(sr.SCHEDULE), 'id')
    for m, r in records.items():
        require(r['survey'] == 'lc'+m.replace('-', '') and r['survey'] in surveys
                and all(r[k] in ('0', '1') for k in FLAGS) and m[5:] > '03', 'Monthly tag '+m)
        require(all(k in available for k in r['other_evidence'].split('|') if k), 'Bad link')
    require(len(records) == 16 and len(available) == len(refs)+len(reports), 'Coverage')
    return records, surveys, refs, reports


def evidence(study, cache, plans):
    records, surveys, refs, reports = ledger()
    for folder, group in [(cache/'after/sources', refs), (cache/'sources',
                          {r['survey']: surveys[r['survey']] for r in records.values()})]:
        for k, spec in group.items():
            loc = folder/(k+'.'+spec['format'])
            meta = read(folder/(k+'.json'))
            require(meta['status'] == 200 and spec['url'] == meta['url'] and
                    digest(loc) == meta['sha256'] == spec['sha256'], 'Document '+k)
    for m, r in records.items():
        doc = surveys[r['survey']]
        require(doc['url'] == plans[m]['report_source'] and
                doc['published'] == plans[m]['release'], 'Match to actual release '+m)
    lib = study/'产业研报'
    index = mapped(rows(lib/'产业研报本地索引_20261227.csv'), '编号')
    for k, r in reports.items():
        require(digest(lib/index[k]['本地相对路径']) == r['sha256'] == index[k]['SHA256'], k)
    txt = sr.extract({'nov': cache/'sources/lc202411.html'}, 'nov')
    value = re.search(r'原样本口径下碳酸锂产量为([\d.]+)万吨', txt)
    require(value and '新增' in txt, 'Original scope for November')
    return float(value[1])*10000


def verified(study, version):
    pl, st = sr.signed.sources(study, version)
    def load(path, source):
        return rows(path, read(source)['local_sha256'][path.name])
    root = study/'真实校准_20261225'
    cl = load(root/('市场'+version)/'clocks.csv', sr.signed.STOCK)
    rt = load(root/('工艺'+version)/'routes.csv', ROUTE)
    dm = load(study/'实据校核_20261225'/('需求'+version)/'months.csv', DEMAND)
    ore = load(root/'入料A'/('复算' if version == 'A' else '核验')/'aligned.csv', ORE)
    return pl, st, cl, mapped(rt, 'month'), mapped(dm, 'month'), mapped(ore, 'month')


def frozen(study):
    from . import dispatch_signal_release as sig
    base = study/'交付与存量_20261226'
    truth, market, accounts = sig.m.inputs(base, study/'交付与货权_20261227')
    require(tuple(sig.intent.NAMES[8:11]) == tuple('q_'+j for j in ROUTES)
            and sig.intent.NAMES[4] == 'q_plan' and sig.intent.NAMES[0] == 'p_basis', 'Ledger order')
    clock = sig.m.clock.observed(base)
    prior, _ = sig.history.series(base, truth, clock)
    y = 100*np.column_stack([clock['plan'], prior, truth[:, 1], truth[:, 0], truth[:, 2]])
    models = {a: 100*np.column_stack([z[:, 4], z[:, 0], market[a][:, 1], market[a][:, 0],
                                     market[a][:, 2], z[:, 8:11]]) for a, z in accounts.items()}
    return np.array(sig.m.advance.DAYS), y, models, clock['expanded']


def subsets(dates, events, expanded):
    rest = np.array([m[5:] > '03' for m in dates])
    require(len(dates) == len(set(dates)) == 22 and set(dates[rest]) == set(events), 'Same support')
    tags = {k: np.array([events.get(m, {}).get(k) == '1' for m in dates]) for k in FLAGS}
    clean = rest & ~tags['maintenance']
    reg = clean & ~expanded
    endpoints = clean & np.array([prev(m) in set(dates[clean]) for m in dates])
    out = dict(all=np.ones(len(dates), bool), non_q1=rest, no_repair=clean, regular=reg,
               both=endpoints, both_regular=endpoints & reg,
               both_no_expansion=endpoints & reg & np.array([prev(m) not in dates[expanded] for m in dates]),
               no_restarts=reg & ~tags['restart'], no_new=reg & ~tags['new_line'],
               no_switch=reg & ~tags['switch'], no_aug=reg & (dates != '2025-08'),
               no_aug_sep=reg & ~np.isin(dates, ['2025-08', '2025-09']),
               no_word_conflict=reg & (dates != '2026-06'))
    return out, tags


def split(p, q, g):
    out = dict(total=cov(p, q), plan=cov(p, g), execution=cov(p, q-g))
    np.testing.assert_allclose(out['total'], out['plan']+out['execution'], atol=1.e-9)
    return out


def deletion(p, q, dates, n):
    if len(q)-n < 3:
        return None
    vals = [(cov(np.delete(p, k), np.delete(q, k)), [str(dates[i]) for i in k])
            for k in combinations(range(len(q)), n)]
    return dict(trials=len(vals), positive=sum(float(x) > 0 for x, _ in vals),
                low=list(min(vals)), high=list(max(vals)))


def accounting(data, models, calendar, dates):
    g, _, q, p, stock = data.T
    gd, qd = g-calendar, q-calendar
    out = dict(n=len(p), monthly=split(p, q, g), daily=split(p, qd, gd),
               drop_one=deletion(p, qd, dates, 1), drop_two=deletion(p, qd, dates, 2),
               stock_cov=cov(p, stock), execution_sd=float(np.std(q-g)), arms={})
    for name, y in models.items():
        h, _, a, b = y[:, :4].T
        np.testing.assert_allclose(y[:, 5:].sum(1), a, atol=1.e-8)
        diff = cov(p, qd)-cov(b, a)
        qterm, pterm = cov((p+b)/2, qd-a), cov(p-b, (qd+a)/2)
        np.testing.assert_allclose(qterm+pterm, diff, atol=1.e-9)
        out['arms'][name] = dict(**split(b, a, h), execution_sd=float(np.std(a-h)),
                                 both_daily=split(b, a-calendar, h-calendar),
                                 real_p_model_q=cov(p, a), model_p_real_daily_q=cov(b, qd),
                                 gap=diff, quantity_part=qterm, price_part=pterm,
                                 routes={k: cov(b, y[:, 5+j]) for j, k in enumerate(ROUTES)})
    return out


def decomposition(dates, table):
    """Exact additive growth of primary output per calendar day."""
    rates, weights, pieces, primary, total = {}, [], [], [], []
    for m in dates:
        pair = [prev(m), m]
        x = np.array([[float(table[t][j+'_t'])/sr.days(t) for j in ROUTES] for t in pair])
        for t in pair:
            rates[t] = np.array([float(table[t][k+'_pct']) for k in ROUTES])
            require(np.all((rates[t] > .5) & (rates[t] <= 100)), 'Unusable operating rate')
        require((x > 0).all(), 'Positive route output')
        before, now = x.sum(1)
        mean = before if before == now else (now-before)/log(now/before)
        v = np.log(x[1]/x[0])
        w = np.divide(x[1]-x[0], v, out=x[0].copy(), where=v != 0)/mean
        weights.append(w)
        pieces.append(100*w*v)
        primary.append(100*log(now/before))
        total.append(100*log((float(table[m]['total_t'])/sr.days(m)) /
                             (float(table[prev(m)]['total_t'])/sr.days(prev(m)))))
    np.testing.assert_allclose(np.sum(pieces, axis=1), primary, atol=1.e-9)
    return np.array(weights), np.array(pieces), np.array(primary), np.array(total), rates


def rate_bounds(dates, rate, coeff):
    """A reused calendar endpoint must have the same rounding error in every comparison."""
    beta = {}
    for m, c in zip(dates, coeff, strict=True):
        beta[m] = beta.get(m, 0.)+c
        beta[prev(m)] = beta.get(prev(m), 0.)-c
    bound = np.zeros(2)
    for m, c in beta.items():
        bound += sorted((c*log(rate[m]-.5), c*log(min(100, rate[m]+.5))))
    return list(map(float, bound))


def by_route(dates, p, q, data, mask):
    w, parts, primary, total, rates = data
    dates, p, q = dates[mask], p[mask], q[mask]
    a, t = primary[mask], total[mask]
    out = dict(primary=cov(p, a), with_recycling=cov(p, t),
               recycling_mix=cov(p, t-a), source_gap=cov(p, q-t))
    for j, k in enumerate(ROUTES):
        r = {m: v[j] for m, v in rates.items()}
        loading = 100*w[mask, j]
        scale = loading*np.array([log(r[m]/r[prev(m)]) for m in dates])
        vals = parts[mask, j]
        low, high = rate_bounds(dates, r, loading*(p-p.mean())/len(p))
        util, contribution = cov(p, scale), cov(p, vals)
        require(low-1.e-9 <= util <= high+1.e-9, 'Rounding range')
        out[k] = dict(contribution=contribution, rate=util, rate_bounds=[low, high],
                      implied_scale=contribution-util, drop_one=deletion(p, vals, dates, 1))
    np.testing.assert_allclose(sum(out[k]['contribution'] for k in ROUTES), out['primary'], atol=1.e-8)
    return out


def clocks(dates, quotes, cl, pl, st, data):
    """Cross-check every shared rank with daily inputs. Never fill a missing trading day."""
    calendar, spot, cpi = quotes
    rank = {(r['month'], int(r['rank'])): r for r in cl}
    require(len(rank) == len(cl), 'Duplicated clock')
    pair, means, end, first, pre = [], [], [], [], []
    gaps = set()
    for i, m in enumerate(dates):
        old = prev(m)
        earlier, current = calendar[old], calendar[m]
        for t in [old, m]:
            require(len(calendar[t]) >= 10, 'Short calendar')
            for k, day in enumerate(calendar[t][:10], 1):
                row = rank[t, k]
                require(row['day'] == day and float(row['spot']) == spot[day], 'Quote clock')
                np.testing.assert_allclose(cpi[t], float(row['cpi']), atol=1.e-9)
        v = np.array([100*log(spot[y]/spot[x]*cpi[old]/cpi[m])
                      for x, y in zip(earlier[:10], current[:10], strict=True)])
        np.testing.assert_allclose(v, [100*float(rank[m, j]['dp']) for j in range(1, 11)], atol=1.e-9)
        np.testing.assert_allclose(v[-1], data[i, 3], atol=1.e-9)
        require(pl[m]['forecast'][:10] < current[9] == st[m]['day']
                and pl[m]['release'][:10] > current[9], 'Plan, spot, actual publishing order')
        pair.append(v)
        # First and last components of change of same-rank monthly growth from rank 1 to 10.
        first.append([100*log(spot[seq[9]]/spot[seq[0]]) for seq in [earlier, current]])
        cut = max(d for d in earlier+current if d < pl[m]['forecast'][:10])
        pre.append(100*log(spot[current[9]]/spot[cut]) if cut in spot else np.nan)
        missing = set(earlier+current)-set(spot)
        gaps.update(missing)
        end.append(100*log(spot[current[-1]]/spot[earlier[-1]]*cpi[old]/cpi[m])
                   if earlier[-1] in spot and current[-1] in spot else np.nan)
        if missing:
            means.append(np.nan)
        else:
            avg = [np.mean([spot[x] for x in seq]) for seq in [earlier, current]]
            means.append(100*log(avg[1]/avg[0]*cpi[old]/cpi[m]))
    pair, first = np.array(pair), np.array(first)
    np.testing.assert_allclose(pair[:, 9], pair[:, 0]+first[:, 1]-first[:, 0], atol=1.e-9)
    return pair, first, np.array(pre), np.array(means), np.array(end), sorted(gaps)


def timing(mask, daily, plan, info, models):
    ranks, move, pre, avg, end, _ = info
    p = ranks[:, 9]
    def sample(ok, **methods):
        return dict(n=int(ok.sum()), **{k: split(v[ok], daily[ok], plan[ok]) for k, v in methods.items()})
    full = mask & np.isfinite(avg) & np.isfinite(end)
    out = dict(ranks=sample(mask, **{str(i+1): ranks[:, i] for i in range(10)}),
               clock_change=sample(mask, current=move[:, 1], previous_base=-move[:, 0]),
               complete=sample(full, rank10=p, monthly_average=avg, last=end),
               plan_window=sample(mask & np.isfinite(pre), rank10=p, before=p-pre, after=pre))
    out['complete']['D_rank10_only'] = cov(models['D'][full, 3], models['D'][full, 2])
    return out


def proxies(dates, pl, st, dm):
    def exit_rate(m):
        return (float(pl[m]['reported'])-float(st[m]['mysteel'])+float(st[prev(m)]['mysteel']))/sr.days(m)
    def growth(m, field):
        if m not in dm or prev(m) not in dm:
            return np.nan
        return 100*log(float(dm[m][field])/float(dm[prev(m)][field])*sr.days(prev(m))/sr.days(m))
    return {k: np.array([f(m) for m in dates]) for k, f in [
        ('net_exit', lambda m: 100*log(exit_rate(m)/exit_rate(prev(m)))),
        ('lfp_production', lambda m: growth(m, 'lfp')),
        ('prior_lfp_production', lambda m: growth(prev(m), 'lfp')),
        ('lfp_installation', lambda m: growth(m, 'lfpgwh'))]}


def downstream(mask, proxies_, prices, daily, plan, dates):
    out = {}
    for k, x in proxies_.items():
        s = mask & np.isfinite(x)
        z, p, q, g = x[s], prices[s], daily[s], plan[s]
        if len(p) < 4:
            out[k] = dict(n=len(p))
            continue
        out[k] = dict(n=len(p), last=str(dates[s][-1]), price=cov(p, z), plan=cov(g, z),
                      execution=cov(q-g, z), output=cov(q, z), price_output=cov(p, q),
                      price_drop_one=deletion(p, z, dates[s], 1),
                      execution_drop_one=deletion(q-g, z, dates[s], 1))
    return out


def menus(study):
    from . import dispatch_contingent_market as cm
    cm.verify(read(cm.PUBLIC))
    rows_ = cm.gather(study/'交付与存量_20261226', study/'交付与货权_20261227')
    def pool(table):
        monthly = []
        for z in table:
            baseline = z['prev_q']
            x = 100*np.column_stack([z['spot'], z['output'], np.log(z['plan']/baseline),
                                     np.log(z['selected']/baseline)])
            require(np.isfinite(x).all(), 'No invalid menu draws')
            monthly.append([*x.mean(0), *[cov(x[:, 0], column) for column in x[:, 1:].T]])
        return np.array(monthly)
    return {'dates': np.array(cm.prior.DAYS), **{a: pool(table) for a, table in rows_.items()}}


def menu_comparison(mask, menus_):
    result = {}
    for a, panel in menus_.items():
        if a == 'dates':
            continue
        p, q, mid, selected, wq, wm, ws = panel[mask].T
        between, within = cov(p, q), float(wq.mean())
        result[a] = dict(between=between, within=within, mixture=between+within,
                         independent_month_mean=between+(1-1/len(p))*within,
                         between_mid=cov(p, mid), between_option=cov(p, selected-mid),
                         between_execution=cov(p, q-selected), within_mid=float(wm.mean()),
                         within_option=float((ws-wm).mean()), within_execution=float((wq-ws).mean()))
    return result


def raw_inputs(dates, pl, rt, ore):
    """Harvest lagged public measurements; never equate imports with factory arrivals."""
    def growth(m, key, lag):
        target = m
        for _ in range(lag):
            target = prev(target)
        x, y = ore[target], ore[prev(target)]
        if key in ('conc', 'smm_lce_t') and x['tax'] != y['tax']:
            return np.nan
        if not x[key] or not y[key]:
            return np.nan
        return 100*log(float(x[key])/float(y[key])*sr.days(prev(target))/sr.days(target))
    def available(m, lag):
        t = m
        for _ in range(lag):
            t = prev(t)
        stamp = max(ore[t]['smm_issued'], ore[prev(t)]['smm_issued'])
        return stamp < pl[m]['forecast'][:10]
    for m in dates:
        for t in (prev(m), m):
            for k in ('sc', 'mica'):
                require(float(rt[t][k+'_t']) == float(ore[t]['th_'+k]), 'Same route edition')
    fields = ['conc', 'smm_lce_t', 'mine', 'mine_mica']
    series = {k: np.array([[growth(m, k, lag) for m in dates] for lag in range(3)]) for k in fields}
    series.update({k: np.array([growth(m, k, 0) for m in dates]) for k in ('th_sc', 'th_mica')})
    series['published'] = np.array([[available(m, lag) for m in dates] for lag in range(3)])
    return series


def feed_check(mask, feeds, dates):
    def score(x, y, ok):
        if ok.sum() < 4:
            return dict(n=int(ok.sum()))
        x, y = x[ok], y[ok]
        return dict(n=len(x), same=int(np.sum(x*y > 0)), cov=cov(x, y),
                    leave_one=deletion(x, y, dates[ok], 1))
    out = {}
    for key in ('conc', 'smm_lce_t', 'mine', 'mine_mica', 'relative'):
        ore = feeds[key] if key != 'relative' else feeds['mine']-feeds['mine_mica']
        y = feeds['th_mica'] if key == 'mine_mica' else feeds['th_sc']
        if key == 'relative':
            y = y-feeds['th_mica']
        common = mask & np.isfinite(ore).all(0)
        out[key] = [score(x, y, common) for x in ore]
        if key == 'smm_lce_t':
            for row, visible in zip(out[key], feeds['published'], strict=True):
                row['before_plan'] = int((common & visible).sum())
    return out


def rank_comparison(mask, qd, parts, ranks):
    primary, total = parts[2:4]
    result = {}
    for key, x in [('primary', primary), ('all_routes', total), ('steel', qd)]:
        values = [cov(x[mask], p[mask]) for p in ranks.T]
        result[key] = dict(positive=sum(v > 0 for v in values), low=min(values), high=max(values))
    return result


def analyze(tables, old_nov, signed, quotes, menu):
    pl, st, cl, rt, dm, ore = tables
    dates, y, models, expanded = signed
    np.testing.assert_array_equal(dates, menu['dates'])
    np.testing.assert_allclose(menu['D'][:, :2], models['D'][:, [3, 2]], atol=1.e-8)
    masks, tags = subsets(dates, ledger()[0], expanded)
    g, _, q, p, stock = y.T
    for i, m in enumerate(dates):
        prior, actual, plan = [float(pl[m][k]) for k in ('prior', 'reported', 'planned')]
        require(prior == float(pl[prev(m)]['reported']) and expanded[i] == ('expanded' in pl[m]['flags']),
                'Actual base and coverage '+m)
        np.testing.assert_allclose([g[i], q[i], stock[i]],
                                   [100*log(plan/prior), 100*log(actual/prior),
                                    100*log(float(st[m]['mysteel'])/float(st[prev(m)]['mysteel']))],
                                   atol=1.e-8)
        for t in (prev(m), m):
            r = rt[t]
            total = sum(float(r[k+'_t']) for k in ROUTES)
            require(total == float(r['primary_t']) == float(st[t]['q']) and int(r['days']) == sr.days(t)
                    and total+float(r['recycle_t']) == float(r['total_t']), 'Route reconciliation '+t)
    h = sr.calendar_change(dates)
    gd, qd = g-h, q-h
    timing_data = clocks(dates, quotes, cl, pl, st, y)
    routes = decomposition(dates, rt)
    inputs = proxies(dates, pl, st, dm)
    feeds = raw_inputs(dates, pl, rt, ore)
    out = dict(base='7b514cf60fb48884822c22a5a962575906fb3401', units='population covariance of 100 log changes',
               input_sha256_lf={str(f.relative_to(ROOT).as_posix()): digest(f, True) for f in PUBLIC},
               dates_missing_spot=timing_data[-1], samples={}, sensitivity={}, tags={})
    for name, mask in masks.items():
        if name not in ('all', 'non_q1', 'no_repair', 'regular', 'no_aug'):
            out['sensitivity'][name] = dict(n=int(mask.sum()), **split(p[mask], qd[mask], gd[mask]),
                                            D=cov(models['D'][mask, 3], models['D'][mask, 2]))
            continue
        arms = {a: z[mask] for a, z in models.items()}
        r = accounting(y[mask], arms, h[mask], dates[mask])
        r.update(timing=timing(mask, qd, gd, timing_data, models),
                 routes=by_route(dates, p, qd, routes, mask),
                 downstream=downstream(mask, inputs, p, qd, gd, dates),
                 ore=feed_check(mask, feeds, dates),
                 rank_by_source=rank_comparison(mask, qd, routes, timing_data[0]),
                 contingent=menu_comparison(mask, menu))
        out['samples'][name] = r
    for name in ('no_repair', 'non_q1'):
        mask = masks[name]
        corrected = qd.copy()
        corrected[dates == '2024-11'] += 100*log(old_nov/float(pl['2024-11']['reported']))
        out['sensitivity'][name+'_nov_old'] = dict(n=int(mask.sum()), **split(p[mask], corrected[mask], gd[mask]))
    for name in ('non_q1', 'regular'):
        mask = masks[name]
        def parts(tag):
            ix = tag[mask]
            return dict(n=int(ix.sum()), **{
                k: float(np.mean((p[mask]-p[mask].mean())*(v[mask]-v[mask].mean())*ix))
                for k, v in [('total', qd), ('plan', gd), ('execution', q-g)]})
        out['tags'][name] = {k: parts(tag) for k, tag in tags.items()}
    # These are historical, explicitly selected influence checks, never a proposed new window.
    for name, mask in [('rest_without_aug', masks['non_q1'] & (dates != '2025-08')),
                       ('rest_without_nov_aug', masks['non_q1'] & ~np.isin(dates, ['2024-11', '2025-08'])),
                       ('no_repair_without_aug', masks['no_repair'] & (dates != '2025-08'))]:
        out['sensitivity'][name] = dict(n=int(mask.sum()), **split(p[mask], qd[mask], gd[mask]))
    return out


def check(out):
    for f in PUBLIC:
        require(out['input_sha256_lf'][f.relative_to(ROOT).as_posix()] == digest(f, True), str(f))
    for k, n in dict(all=22, non_q1=16, no_repair=10, regular=9, no_aug=8).items():
        r = out['samples'][k]
        require(r['n'] == n and r['timing']['ranks']['n'] == n, 'Sample count')
        np.testing.assert_allclose(r['timing']['ranks']['10']['total'], r['daily']['total'], atol=1.e-9)
        np.testing.assert_allclose(r['contingent']['D']['between'], r['arms']['D']['total'], atol=1.e-8)
        for arm in r['contingent'].values():
            for key in ('between', 'within'):
                np.testing.assert_allclose(arm[key], sum(arm[key+'_'+x] for x in ('mid', 'option', 'execution')),
                                           atol=1.e-8)
    np.testing.assert_allclose(out['samples']['all']['monthly']['total'], 19.1621, atol=.0001)
    np.testing.assert_allclose(out['samples']['non_q1']['daily']['total'], 13.4217, atol=.0001)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('study', 'book', 'cache', 'out'):
        parser.add_argument('--'+name, type=Path)
    args = parser.parse_args()
    if not any(vars(args).values()):
        ledger()
        check(read(CAT/'summary.json'))
        print('Public references and accounting only. Private rows were not read.')
        return
    require(all(vars(args).values()) and not args.out.exists() and ROOT not in args.out.resolve().parents,
            'Supply all four local paths and a new non-repository output')
    from . import quote_split
    tables = verified(args.study, 'A')
    require(tables == verified(args.study, 'B'), 'Matching editions')
    old_nov = evidence(args.study, args.cache, tables[0])
    quotes = quote_split.inputs(args.study, args.book)[:3]
    out = analyze(tables, old_nov, frozen(args.study), quotes, menus(args.study))
    check(out)
    write_json(args.out, out)
    print('Verified local sources and frozen panels. Aggregate results saved.')


if __name__ == '__main__':
    main()
