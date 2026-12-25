"""Independent two-stage reconstruction using daily bars, raw weekly labels and QR projection."""
import argparse
from datetime import date
from itertools import product
import json
from math import log
from pathlib import Path

import numpy as np

from .record import (ROOT, VERIFY, check_hashes, close, digest, doc, fingerprints, finish,
                     intake, mapped, months, private_directory, read, require, rows, write_json)

MAIN = VERIFY/'lc_evidence_live_split_20261225.json'
OUT = VERIFY/'lc_evidence_live_split_audit_20261225.json'
PRIOR = ROOT/'references/lc_phase1_gfex_extra_20261216.json'
EXTRA = ROOT/'references/lc_evidence_emp_validation_20261225.json'
MARKET = VERIFY/'lc_evidence_emp_market_20261225.json'
PRICE = VERIFY/'lc_evidence_emp216_20261225.json'
FILES = [Path(__file__).resolve(), MAIN, PRIOR, EXTRA, MARKET, PRICE, doc('intake')]
DATES = months('2024-05', '2025-09')
SPREADS = ['b', 's', 'k']
MEASURES = 'U D O T A R W V I dU dD dT C B X'.split()


def reconstruct(study):
    home = study/'第一阶段_产业依据与方程检验/研究复核'
    original = mapped(read(PRIOR)['files'], 'name')
    extra = read(EXTRA)['sources']
    raw = {}
    for t in months('2024-01', '2026-12'):
        code = 'LC'+t.replace('-', '')[2:]
        if t > '2026-09':
            key = 'sina'+code[2:]
            file = study/'真实校准_20261225/后段核对来源A'/(key+'.txt')
            expected = extra[key]['sha256']
        else:
            file = home/'补采_期货'/('sina_'+code.lower()+'.txt')
            expected = original[file.name]['sha256']
        require(digest(file) == expected, 'Daily contract changed')
        text = file.read_text(encoding='utf8')
        raw[code] = mapped(json.JSONDecoder().raw_decode(text[text.index('[{'):])[0], 'd')
    dates = sorted({d for code in raw for d in raw[code]})
    labels = intake(home, 'lc_inventory.csv')
    levels = {m: max([z for z in labels if z['date'].startswith(m)], key=lambda x: x['date']) for m in DATES}
    folder = study/'数据归档_20261225/归档A'
    prices = rows(folder/'06_prices/emp216_daily.csv', read(PRICE)['local_sha256']['daily.csv'])
    battery = mapped([x for x in prices if x['column'] == 'B'], 'day')
    base = mapped(rows(folder/'03_market/emp_market_clocks.csv',
                       read(MARKET)['local_sha256']['clocks.csv']), 'day')
    result = {}
    for i in range(10):
        records = []
        for m in DATES:
            a = levels[m]
            d = [k for k in dates if k[:7] == m][i]
            x = base[d]
            require(int(x['rank']) == i+1 and x['month'] == m, 'Trading calendar')
            u, down, other = [float(a[k]) for k in ('smelter_t', 'downstream_t', 'other_t')]
            t, total = u+down, u+down+other
            close(total, float(a['stock_t']))
            z = dict(day=d, month=m, rank=i+1, label=a['date'], U=u, D=down, O=other, T=t, A=total,
                     V=u/total, W=u/t, R=u/down, I=float(x['mysteel']), cpi=float(x['cpi']),
                     q=sum(float(x[k]) for k in ('sc', 'mica', 'salt')),
                     spot=float(x['spot']), wind=float(battery[d]['value']))
            for j in [1, 2]:
                code = 'LC'+str(np.datetime64(m, 'M')+j)[2:].replace('-', '')
                bar = raw[code][d]
                z['code'+str(j)] = code
                z['close'+str(j)] = float(bar['c'])
                z['settle'+str(j)] = float(bar['s'])
                z['in_range'+str(j)] = int(float(bar['l']) <= float(bar['s']) <= float(bar['h']))
            records.append(z)
        result[i+1] = records
    return result


def reconstruct_links(panel, price, quote):
    links = []
    for i in range(1, len(panel)):
        p, r = panel[i-1], panel[i]
        f, g, spot = [log(r[k]) for k in (quote+'1', quote+'2', price)]
        def growth(k):
            return log(r[k])-log(p[k])
        # Direct product expansion of the share component.
        prev = p['q'] * (p['U']+p['D'])
        x = (r['U']*p['D']-p['U']*r['D']) / prev
        du, dd = (r['U']-p['U'])/p['q'], (r['D']-p['D'])/p['q']
        links.append(dict(rank=r['rank'], prev=p['month'], month=r['month'], day=r['day'], label=r['label'],
                          quote=quote, spot=price, ok=int(r['in_range1']+r['in_range2'] == 2),
                          b=f-spot, s=g-f, k=2*f-g-spot,
                          p=growth(price)-growth('cpi'), p_orig=growth('spot')-growth('cpi'), qg=growth('q'),
                          U=growth('U'), D=growth('D'), O=growth('O'), T=growth('T'), A=growth('A'),
                          R=growth('U')-growth('D'), W=growth('U')-growth('T'), V=growth('U')-growth('A'),
                          I=growth('I'), dU=du, dD=dd, dT=du+dd, X=x, C=du-x, B=dd+x))
    return links


def alternate(records, mode):
    fields = SPREADS+MEASURES
    y = np.array([[r[k] for k in fields] for r in records])
    if mode == 'raw':
        regressors = np.ones((len(records), 1))
    else:
        key = 'p_orig' if mode == 'fixed' else 'p'
        regressors = np.array([[1., r[key], r['qg']] for r in records])
    q, _ = np.linalg.qr(regressors)
    z = y-q@(q.T@y)
    covariance = np.cov(z, rowvar=False)
    scale = np.sqrt(np.diag(covariance))
    standardized = covariance / np.outer(scale, scale)
    results = {}
    for item in MEASURES:
        j = fields.index(item)
        for i, name in enumerate(SPREADS):
            results[item+'_'+name] = standardized[i, j]
            if i != 0:
                results[item+'_c'+name] = covariance[i, j]/(scale[j]*scale[0])
    for name, var, total in [('logU', 'U', 'T'), ('levelU', 'dU', 'C'), ('levelD', 'dD', 'B')]:
        split = z[:, fields.index(total)]
        main = z[:, fields.index(var)]
        for i, leg in enumerate(SPREADS):
            den = np.linalg.norm(z[:, i])*np.linalg.norm(main)
            results[name+'_scale_'+leg] = (z[:, i]@split)/den
            results[name+'_share_'+leg] = (z[:, i]@(main-split))/den
    for field, other in [('R', 'T'), ('W', 'T'), ('X', 'dT')]:
        q2, _ = np.linalg.qr(np.column_stack([regressors, y[:, fields.index(other)]]))
        a = y[:, [0, 1, 2, fields.index(field)]]
        values = np.corrcoef(a-q2@(q2.T@a), rowvar=False)
        for j, leg in enumerate(SPREADS):
            results[field+'_adj_'+leg] = values[j, 3]
    return dict(n=len(records), **results)


def compare(a, b):
    require(set(a) == set(b), 'Fields changed')
    for key, value in b.items():
        if isinstance(value, str):
            require(a[key] == value, 'Mismatched calendar or marker')
        else:
            close(float(a[key]), float(value), 1.e-10)
    return len(b)


def recalc(group, row):
    family = row['family']
    if family == 'full':
        return group
    if family == 'range':
        return [r for r in group if r['ok']]
    start = DATES.index(row['drop'])
    end = start+int(family[-1])
    require(family.startswith('drop') and end <= len(DATES), 'Block deletion')
    return [r for i, r in enumerate(group, 1) if i < start or i > end]


def run(study, first, out):
    destination = private_directory(out)
    public = read(MAIN)
    tables = {name: rows(first/name, sha) for name, sha in public['local_sha256'].items()}
    panel = reconstruct(study)
    grouped = {(rank, source, quote): reconstruct_links(panel[rank], source, quote)
               for rank, source, quote in product(range(1, 11), ['spot', 'wind'], ['close', 'settle'])}
    levels, links, stats, errors = 0, 0, 0, []
    measures = {}
    for r in tables['levels.csv']:
        levels += compare(r, panel[int(r['rank'])][DATES.index(r['month'])])
    for r in tables['links.csv']:
        ref = grouped[int(r['rank']), r['spot'], r['quote']]
        links += compare(r, ref[DATES.index(r['month'])-1])
    seen = set()
    for r in tables['stats.csv']:
        spec = (int(r['rank']), r['spot'], r['quote'])
        ref = recalc(grouped[spec], r)
        label = (*spec, r['mode'], r['family'], r['drop'])
        require(label not in seen, 'Duplicate configuration')
        seen.add(label)
        y = alternate(ref, r['mode'])
        stats += compare({key: r[key] for key in y}, y)
        key = '.'.join(map(str, label[:-1]))
        if key in public['main']:
            compare(public['main'][key], y)
        if r['mode'] != 'real':
            continue
        measures.setdefault(r['family'], []).append(y)
        for n in ['D', 'W', 'R', 'X']:
            b, s = float(y[n+'_b']), float(y[n+'_s'])
            if not (b > 0 and s < 0 if n == 'D' else b < 0 and s > 0):
                errors.append({k: r[k] for k in ['rank', 'spot', 'quote', 'family', 'drop']} |
                              dict(item=n, n=y['n'], b=b, s=s))
    totals = {}
    for family in ['full', 'drop1', 'drop2', 'drop3']:
        items = measures[family]
        target = public['sensitivity'][family]
        require(len(items) == target['cases'], 'Independent sample size')
        for key, values in target['metrics'].items():
            for j, leg in enumerate(SPREADS):
                v = [x[key+'_'+leg] for x in items]
                close(min(v), values[leg][0])
                close(max(v), values[leg][1])
                require(sum(x < 0 for x in v) == values['negative'][j], 'Directional count')
            require(sum(x[key+'_b'] < 0 < x[key+'_s'] for x in items) == values['negative_positive']
                    and sum(x[key+'_b'] > 0 > x[key+'_s'] for x in items) == values['positive_negative'],
                    'Joint counts')
        totals[family] = {k: sum(r['item'] == k and r['family'] == family for r in errors)
                          for k in ('D', 'W', 'R', 'X')}
    lags = [(date.fromisoformat(r['label'])-date.fromisoformat(r['day'])).days for r in panel[10]]
    report = dict(sha256_lf=fingerprints(FILES), records=[len(t) for t in tables.values()],
                  fields=[levels, links, stats], tolerance=1.e-10, rank10_days_after=[min(lags), max(lags)],
                  cases=len(seen), exceptions=totals)
    return finish(destination, report, {'counterexamples.csv': errors})


def verify(v):
    check_hashes(v, FILES)
    require(v['cases'] == 1968 and v['records'] == [170, 640, 1968] and v['rank10_days_after'] == [8, 17]
            and sum(v['fields']) > 200000 and v['tolerance'] == 1.e-10, 'Independent replay support')
    require(set(v['exceptions']) == {'full', 'drop1', 'drop2', 'drop3'} and
            all(set(k) == {'W', 'R', 'D', 'X'} for k in v['exceptions'].values()), 'Case coverage')
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('study', 'first', 'out'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    result = run(args.study, args.first, args.out)
    verify(result)
    if args.publish:
        write_json(OUT, result)
    else:
        require(result == read(OUT), 'Independent replay differs')
    print(result['records'], result['fields'], result['exceptions'])
