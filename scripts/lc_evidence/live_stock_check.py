"""Independent QR check and post-result calendar stress test. No structural inference."""
import argparse
from datetime import date
from itertools import product
from math import log
from pathlib import Path

import numpy as np

from .record import (ROOT, VERIFY, check_hashes, close, digest, doc, fingerprints, finish,
                     intake, mapped, months, private_directory, read, require, rows, write_json)

PLAN = ROOT / 'references/lc_evidence_live_stock_check_20261225.json'
require(digest(PLAN, True) == '5857c332a6b99073f164de5de8d110e30ec1264637077edeab058b7530d325e7',
        'Changed supplemental check')
MAIN = VERIFY/'lc_evidence_live_stock_20261225.json'
OUT = VERIFY/'lc_evidence_live_stock_audit_20261225.json'
CATALOG = ROOT/'data/catalog/private_tables.csv'
WIND = ROOT/'references/lc_evidence_emp216_20261225.json'
FILES = [PLAN, MAIN, Path(__file__).resolve(), CATALOG, WIND, doc('intake'),
         *[VERIFY/f'lc_evidence_{k}_20261225.json'
           for k in ('survey_extension', 'survey_followup', 'late_overlap')]]
PRICES = ['SMM', 'Wind_fixed', 'Wind']
QUOTES = ['close', 'settle']
DATES = months('2024-01', '2026-06')
BOOK = DATES[4:21]


def inputs(study):
    files = mapped(rows(CATALOG), 'asset')
    arc = study/'数据归档_20261225/归档A'
    survey = study/'改期与市场_20261225'

    def archived(file):
        return rows(arc/file, files[file]['sha256'])

    def linked(file, source):
        ref = read(VERIFY/f'lc_evidence_{source}_20261225.json')
        return rows(survey/file, ref['local_sha256'][Path(file).name])

    require(read(WIND)['series']['B']['series'] == 'lc_battery_wind', 'Wind product')
    wind = mapped([r for r in archived('06_prices/emp216_daily.csv') if r['column'] == 'B'], 'day')
    market = archived('03_market/emp_market_clocks.csv')
    old = linked('调查扩展A/月度/articles.csv', 'survey_extension')
    new = linked('调查延续A/月度/late.csv', 'survey_followup')
    require(all(new[0][k] == old[-1][k] for k in ('month', 'stock_mysteel', 'published', 'source_url')),
            'Release bridge')
    # Independently take the second capture in the overlapping month.
    survey_data = mapped(old[:-1]+new, 'month')
    require(list(survey_data) == DATES, 'Monthly stock')
    weekly = sorted(intake(study/'第一阶段_产业依据与方程检验/研究复核', 'lc_inventory.csv'),
                    key=lambda r: r['date'])
    chart = linked('后期核验A/weekly_interval.csv', 'late_overlap')
    first, last, plotted = {}, {}, {}
    for t in BOOK:
        weeks = [r for r in weekly if r['date'].startswith(t)]
        first[t], last[t] = weeks[0], weeks[-1]
        require(float(last[t]['total_minus_three']) == 0, 'Original monthly arithmetic')
    for t in DATES[21:26]:
        plotted[t] = max([r for r in chart if r['date'].startswith(t)], key=lambda r: r['date'])
    tables = {}
    for rank in range(1, 15):
        listed = [r for r in market if int(r['rank']) == rank]
        require([r['month'] for r in listed] == DATES[4:30 if rank <= 10 else 26], 'Clock length')
        panel = []
        for r in listed:
            m, d = r['month'], r['day']
            labels = {}
            for field, cutoff in [('opening', m+'-01'), ('known', d)]:
                month = next(t for t in reversed(DATES[1:]) if all(
                    survey_data[k]['published'][:10] < cutoff for k in [t, DATES[DATES.index(t)-1]]))
                labels[field] = month
                require(month == r['open_month' if field == 'opening' else 'pre_day_month'], 'As-of label')
            variation = {}
            if m in last:
                earlier = [x for x in weekly if x['date'] < d]
                variation.update(first=first[m], last=last[m], before=earlier[-1])
                require(last[m]['date'] == r['smm_label'], 'Label date')
            record = dict(month=m, day=d, **labels, **variation, SMM=log(float(r['spot'])),
                          Wind=log(float(wind[d]['value'])), cpi=log(float(r['cpi'])),
                          q=log(sum(map(float, (r['sc'], r['mica'], r['salt'])))),
                          close=log(float(r['close'])), settle=log(float(r['settle'])))
            for key, name in [('month', 'a'), ('opening', 'o'), ('known', 'k')]:
                record[name] = log(float(survey_data[record[key]]['stock_mysteel']))
            panel.append(record)
        tables[rank] = panel
    return tables, plotted


def previous(t):
    return DATES[DATES.index(t)-1]


def observations(panel):
    result = []
    for old, new in zip(panel, panel[1:]):
        timing = [old['known'], new['known'], new['opening']]
        rec = dict(month=new['month'], refs={old['month'], new['month'], *timing,
                                              *(previous(z) for z in timing)},
                   D=new['a']-old['a'], V=new['k']-old['k'], H=new['a']-new['k'], L=old['k']-old['a'],
                   before=new['o']-old['k'], within=new['k']-new['o'])
        for name in ('SMM', 'Wind', 'q', 'cpi'):
            rec[name] = new[name]-old[name]
        for f in QUOTES:
            for p in ['SMM', 'Wind']:
                rec[p+'_'+f] = new[f]-new[p]
        if 'last' in new:
            for label in ['first', 'last', 'before']:
                x, y = new[label], old[label]
                diff = lambda k: log(float(x[k])) - log(float(y[k]))
                a = diff('smelter_t')
                b = diff('stock_t')
                num = lambda z: float(z['downstream_t']) + float(z['other_t'])
                rec[label+'_share'] = a-b
                rec[label+'_logratio'] = a-log(num(x)/num(y))
                rec[label+'_total'] = b
                if label != 'last':
                    continue
                rec.update(total=b, share=a-b, wedge=rec['D']-a, S=a, discrepancy=0.)
                den = float(x['stock_t']) - float(y['stock_t'])
                for part in ['downstream', 'smelter', 'other']:
                    share = float(x[part+'_t']) - float(y[part+'_t'])
                    rec[part] = (b/den if den else 1./float(x['stock_t'])) * share
        result.append(rec)
    return result


def residualized(records, price, quote, mode, fields):
    def values(name):
        return np.array([r[name] for r in records])
    b = values(('SMM' if price == 'SMM' else 'Wind')+'_'+quote)
    p = values('Wind' if price == 'Wind' else 'SMM')
    controls = [np.ones(len(records))]
    if mode == 'expost':
        controls += [p-values('cpi'), values('q')]
    if mode == 'nominal':
        controls += [p]
    z = np.column_stack([b, *map(values, fields)])
    q, rr = np.linalg.qr(np.column_stack(controls))
    require(min(abs(np.diag(rr))) > 1.e-10, 'Controls linearly dependent')
    return dict(zip(['b', *fields], (z-q@(q.T@z)).T, strict=True))


def rho(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def hold(x, y, z):
    a, b, c = rho(x, z), rho(y, z), rho(x, y)
    return (c-a*b) / ((1-a*a)*(1-b*b))**.5


def support(records, key):
    block = key['block']
    subset = {'prior': records[:21], 'seen': records[21:], 'book': records[:16], 'pooled': records}[block]
    drop = key.get('dropped')
    if not drop:
        return subset
    if key['form'] == 'link':
        return [r for r in subset if r['month'] != drop]
    if block == 'book':
        return [r for r in subset if drop not in (r['month'], previous(r['month']))]
    return [r for r in subset if drop not in r['refs']]


def independent(records, key):
    subset = support(records, key)
    fields = (['D', 'S', 'total', 'share', 'wedge', 'downstream', 'smelter', 'other', 'discrepancy']
              if key['block'] == 'book' else ['D', 'V', 'H', 'L', 'before', 'within'])
    data = residualized(subset, key['price'], key['quote'], key['mode'], fields)
    b, d = data['b'], data['D']
    den = float(np.std(b) * np.std(d))
    vals = {'c_'+k: float(np.mean((b-b.mean())*(data[k]-data[k].mean()))) / den for k in fields}
    for k in (['S', 'total'] if key['block'] == 'book' else ['V']):
        vals['corr_b_'+k] = rho(b, data[k])
        vals['corr_D_'+k] = rho(d, data[k])
        if key['block'] != 'seen':
            vals['conditional_'+k] = hold(b, d, data[k])
            vals['projection_'+k] = vals['corr_b_'+k] * vals['corr_D_'+k]
            vals['remainder_'+k] = rho(b, d) - vals['projection_'+k]
    if key['block'] == 'book':
        vals.update(corr_b_share=rho(b, data['share']), corr_b_wedge=rho(b, data['wedge']),
                    corr_S_given_D=hold(b, data['S'], d))
    return dict(n=len(subset), **vals), (b-b.mean())/(den*len(b))


def chart_vertices(panel, plotted, weights):
    """Evaluate every per-month vertex against both incident links, keeping dependencies intact."""
    bands = {name: [0., 0.] for name in ('share', 'total', 'S', 'wedge')}
    for i, r in enumerate(panel[:22]):
        if i < 17:
            row = r['last']
            candidates = [(float(row['smelter_t']), float(row['stock_t']))]
        else:
            record = plotted[r['month']]
            candidates = []
            for a, b, c in product(['lo', 'hi'], repeat=3):
                s = float(record['smelter_'+a])
                total = s + float(record['downstream_'+b]) + float(record['other_'+c])
                candidates.append((s, total))
        local = {key: [] for key in bands}
        for s, total in candidates:
            levels = dict(share=log(s)-log(total), total=log(total), S=log(s), wedge=r['a']-log(s))
            for key, val in levels.items():
                current = weights[i-1] * val if i else 0.
                following = weights[i] * val if i < 21 else 0.
                local[key].append(float(current - following))
        for key, vals in local.items():
            bands[key][0] += min(vals)
            bands[key][1] += max(vals)
    return {k+'_'+side: band[j] for k, band in bands.items() for j, side in enumerate(['lo', 'hi'])}


def compare(root, panel, records, plotted):
    certificate = read(MAIN)
    hashes = certificate['local_sha256']
    details, weights = [], {}
    omit = {'block', 'rank', 'price', 'quote', 'mode', 'dropped', 'form'}

    def match(item, calculated):
        fields = {k for k, v in item.items() if v != '' and k not in omit}
        require(fields == set(calculated), 'Independent fields do not match')
        difference = max(abs(float(item[k])-calculated[k]) for k in fields)
        require(difference < 1.e-10, 'Independent numerical check failed')
        details.append(dict(file=name, row=ix, items=len(fields), within_tolerance=True))

    for name in ['estimates.csv', 'omitted.csv', 'bounds.csv']:
        for ix, r in enumerate(rows(root/name, hashes[name]), 1):
            rank = int(r['rank'])
            spec = (rank, r['price'], r['quote'], r['mode'])
            if name == 'bounds.csv':
                match(r, chart_vertices(panel[rank], plotted, weights[spec]))
                continue
            result, w = independent(records[rank], r)
            match(r, result)
            if name == 'estimates.csv' and r['block'] == 'prior':
                require(spec not in weights, 'Repeated base specification')
                weights[spec] = w
            if rank == 10 and name == 'estimates.csv':
                basekey = '.'.join(r[k] for k in ['block', 'price', 'quote', 'mode'])
                if basekey in certificate['primary']:
                    for k, val in result.items():
                        close(certificate['primary'][basekey][k], val, 1.e-10)
    return details


def label_counts(table, label):
    x = table[:17]
    ages = [(date.fromisoformat(r['day'])-date.fromisoformat(r[label]['date'])).days for r in x]
    return dict(label=label, days_min=min(ages), days_max=max(ages),
                earlier=sum(t > 0 for t in ages), same=sum(t == 0 for t in ages),
                later=sum(t < 0 for t in ages),
                previous=sum(r[label]['date'][:7] != r['month'] for r in x),
                repeats=len(x)-len({r[label]['date'] for r in x}))


def stress(tables, observations):
    variants, clocks = [], []
    for rank, records in observations.items():
        for label in ['last', 'first', 'before']:
            clocks.append(label_counts(tables[rank], label) | dict(rank=rank))
            drops = ['', *BOOK] if label == 'last' else ['']
            for price, quote, drop in product(PRICES, QUOTES, drops):
                sample = [r for r in records[:16] if drop not in (r['month'], previous(r['month']))]
                vals = residualized(sample, price, quote, 'expost',
                                    [label+'_'+k for k in ['share', 'logratio', 'total']])
                b, z, ratio, total = (vals[key] for key in
                                      ['b', label+'_share', label+'_logratio', label+'_total'])
                variants.append(dict(rank=rank, price=price, quote=quote, label=label, dropped=drop,
                                     n=len(sample), share=rho(b, z), given_total=hold(b, z, total),
                                     ratio=rho(b, ratio), ratio_given_total=hold(b, ratio, total)))
    return variants, clocks


def aggregates(data, dates):
    def group(rows, keys):
        result = dict(n=len(rows))
        for k in keys:
            vals = [v[k] for v in rows]
            result[k] = dict(low=min(vals), high=max(vals), negative=sum(x < 0 for x in vals))
        return result

    by_spec, calendar, key10 = {}, {}, {}
    for label in ['last', 'first', 'before']:
        used = [v for v in dates if v['label'] == label]
        calendar[label] = {k: sum(v[k] for v in used) for k in ('earlier', 'same', 'later', 'previous', 'repeats')}
        calendar[label].update(min_days=min(v['days_min'] for v in used), max_days=max(v['days_max'] for v in used),
                               rank10=next(r for r in used if r['rank'] == 10))
        for price, quote in product(PRICES, QUOTES):
            candidates = [v for v in data if v['price'] == price and v['quote'] == quote and v['label'] == label]
            key = '.'.join([label, price, quote])
            keys = ['share', 'given_total', 'ratio', 'ratio_given_total']
            rank10 = next(r for r in candidates if r['rank'] == 10 and not r['dropped'])
            key10[key] = {k: rank10[k] for k in keys}
            for mode in (['all', 'cross'] if label == 'last' else ['all']):
                rows_used = [r for r in candidates if bool(r['dropped']) == (mode == 'cross')]
                by_spec[key+'.'+mode] = group(rows_used, keys)
    return calendar, by_spec, key10


def run(study, first, out):
    work = private_directory(out)
    tables, plotted = inputs(study)
    records = {rank: observations(p) for rank, p in tables.items()}
    checked = compare(first, tables, records, plotted)
    data, dates = stress(tables, records)
    calendar, spec, ten = aggregates(data, dates)
    result = dict(sha256_lf=fingerprints(FILES), step='independent and post-result sensitivity',
                  checks={name: sum(v['file'] == name for v in checked)
                          for name in ['estimates.csv', 'omitted.csv', 'bounds.csv']},
                  numeric_fields=sum(v['items'] for v in checked), tolerance=1.e-10,
                  variants=len(data), calendar=calendar, stress=spec, rank10=ten)
    return finish(work, result, {'checked.csv': checked, 'composition.csv': data, 'clock_counts.csv': dates})


def verify(record):
    check_hashes(record, FILES)
    require(record['checks'] == {'estimates.csv': 648, 'omitted.csv': 762, 'bounds.csv': 224}
            and record['variants'] == 1680 and len(record['stress']) == 24,
            'Missing checks or contrasts')
    for key, row in record['stress'].items():
        require(row['n'] == (14*17 if key.endswith('cross') else 14), 'Rank/deletion grid')
        for k in ['share', 'given_total', 'ratio', 'ratio_given_total']:
            r = row[k]
            require(-1 <= r['low'] <= r['high'] <= 1 and 0 <= r['negative'] <= row['n'],
                    'Correlation support')
    require(record['calendar']['before']['earlier'] == 14*17 and
            record['calendar']['last']['rank10']['later'] == 17, 'Timing check')
    return True


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    for field in ('study', 'first', 'out'):
        a.add_argument('--'+field, required=True, type=Path)
    a.add_argument('--publish', action='store_true')
    opts = a.parse_args()
    r = run(opts.study, opts.first, opts.out)
    verify(r)
    if opts.publish:
        write_json(OUT, r)
    else:
        require(r == read(OUT), 'Independent certificate mismatch')
    print(r['checks'], r['numeric_fields'], r['variants'])
