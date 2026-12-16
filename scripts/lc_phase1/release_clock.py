"""Inventory only the sources on hand. A date in a report's URL is a proxy, not a verified public timestamp."""
from datetime import date, timedelta
from pathlib import Path
from collections import Counter
import argparse
import csv
import json
import re

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / 'references/lc_phase1_calendar_20261216.json'
CPI = ROOT / 'data/public_downloads/nbs_monthly_price_indices.csv'
CUTOFF_DAYS = (0, 5, 10, 15, 31, 62, 93, 184, 366)


def ensure(ok, label):
    if not ok:
        raise ValueError(label)


def read_csv(file):
    with file.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save_csv(file, rows):
    with file.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def month_end(m):
    d = date.fromisoformat(m + '-01')
    return ((d + timedelta(days=32)).replace(day=1) - timedelta(days=1))


def combine(*days):
    # No implicit substitution if any observation needed for the difference is absent.
    return max(days) if all(days) else None


def report_day(d, hold=0):
    return max(date.fromisoformat(d['cover']), date.fromisoformat(d['path_day'])) + timedelta(days=hold)


def first_pair(reports, months, field, hold=0):
    candidates = [(report_day(info, hold), key) for key, info in reports.items()
                  if all(m in info[field] for m in months)]
    return min(candidates, default=(None, None))


def load():
    return json.loads(INDEX.read_text(encoding='utf8'))


def calendar(record, hold=0):
    ensure(isinstance(hold, int) and hold >= 0, 'Nonnegative delay')
    reports = record['weekly']
    months = record['months']
    ensure(len(months) == 35 and months[0]['month'] == '2022-11' and months[-1]['month'] == '2025-09', 'Calendar')
    table = []
    for i, meta in enumerate(months):
        m = meta['month']
        end = month_end(m)
        prev = table[-1] if i else {}
        if i:
            ensure(prev['end'] + timedelta(days=1) == end.replace(day=1), 'Compressed time')
        cpi = date.fromisoformat(meta['cpi'])
        ensure(cpi > end, 'Deflator preceding publication')
        flash = date.fromisoformat(meta['smm'][:10])
        late = flash > end
        issue = [date.fromisoformat(v) if v else None for v in meta['dekads']]
        ensure(len(issue) == 3 and (not issue[-1] or issue[-1] > end), 'Late dekad')
        aux = combine(*issue)
        p = combine(cpi, prev.get('cpi'))
        basket = combine(aux, prev.get('complete'), p)
        # These are calendar dates for data on month t. No real price or mine quote
        # is certified to have been delivered at a particular time by the vendor.
        pair, key = first_pair(reports, [m], 'national', hold)
        row = dict(month=m, end=end, cpi=cpi, announcement=flash, release=meta['smm'],
                   rate_decimals=meta['rate_decimals'], unit=meta['amount_kind'],
                   timing='after' if late else 'before' if flash < end else 'on_last_day',
                   complete=aux, national=pair, national_key=key,
                   P=p, M=basket, relative_PM=combine(aux, prev.get('complete')),
                   Q_rate=flash if i else None, Q_late=flash if i and late else None,
                   Q_level=combine(flash, prev.get('announcement')) if i and
                   meta['amount_kind'] != 'none' and prev['unit'] != 'none' else None,
                   Q_tonne=combine(flash, prev.get('announcement')) if i and
                   meta['amount_kind'] == prev['unit'] == 'tonne' else None)
        # Adjacent Q and U observations from the same report for BOTH months.
        for field, name in [('national', 'QU'), ('by_route', 'QU_route'), ('quantity', 'Q_table')]:
            day, source = first_pair(reports, [prev['month'], m], field, hold) if i else (None, None)
            row[name] = day
            row[name + '_source'] = source
        row['PQ_rate_M'] = combine(p, row['Q_rate'], basket)
        row['PQ_late_M'] = combine(p, row['Q_late'], basket)
        row['PQ_level_M'] = combine(p, row['Q_level'], basket)
        row['PQ_tonne_M'] = combine(p, row['Q_tonne'], basket)
        row['PQ_table_M'] = combine(p, row['Q_table'], basket)
        row['PQUM'] = combine(p, row['QU'], basket)
        row['PQUM_route'] = combine(p, row['QU_route'], basket)
        if row['PQUM']:
            ensure(row['PQUM_route'] is None or row['PQUM'] <= row['PQUM_route'], 'Route before total')
        table.append(row)
    return table


FIELDS = ('P', 'M', 'relative_PM', 'Q_rate', 'Q_late', 'Q_level', 'Q_tonne', 'Q_table', 'QU',
          'QU_route', 'PQ_rate_M', 'PQ_late_M', 'PQ_level_M', 'PQ_tonne_M', 'PQ_table_M', 'PQUM', 'PQUM_route')


def coverage(table, hold):
    last = table[-1]['end']
    def stats(k):
        lags = [(r[k] - r['end']).days for r in table if r[k]]
        fixed = [r for r in table if r[k] and r[k] <= last]
        result = dict(field=k, report_hold_days=hold, eventually=len(lags),
                      at_sample_end=len(fixed), at_next_month_end=sum(
                          r[k] <= month_end((r['end'] + timedelta(days=1)).isoformat()[:7])
                          for r in table if r[k]))
        for wait in CUTOFF_DAYS:
            result['by_day_' + str(wait)] = sum(days <= wait for days in lags)
        s = sorted(lags)
        return dict(**result, min_days=min(s), median_days=(s[len(s)//2]+s[(len(s)-1)//2])/2, max_days=max(s))
    return [stats(k) for k in FIELDS]


def check_metadata(record):
    registry = {v['key']: v for v in read_csv(ROOT / 'references/lc_phase1_sources_20261216.csv')}
    cpi = {v['month']: v for v in read_csv(CPI) if v['measure'] == 'mom' and v['series'] == 'CPI'}
    for k, v in record['weekly'].items():
        info = registry.get(k) or record['additional_sources'][k]
        filename = info['url'].split('/')[-1]
        token = re.fullmatch(r'(\d{4})(\d\d)(\d\d)\d{6}_\d+\.pdf', filename)
        ensure(token and '-'.join(token.groups()) == v['path_day'], k)
        for a in ('national', 'quantity', 'by_route'):
            series = v[a]
            ensure(series == sorted(set(series)) and all(m < v['cover'][:7] for m in series), k)
        ensure(set(v['by_route']) <= set(v['national']) <= set(v['quantity']), k)
    for row in record['months']:
        m = row['month']
        ensure(row['cpi'] == cpi[m]['release_date'], 'CPI ' + m)
        for n, dt in enumerate(row['dekads'], 1):
            issue = registry.get(f'issue_{m}_{n}')
            ensure(bool(issue) == bool(dt), m)
        k = row['smm_key']
        if k == 'SMM_202408_brief':
            ensure(m == '2024-08' and row['amount_kind'] == 'none', 'August')
        else:
            labels = (m, f'{m[:4]}年{int(m[5:])}月')
            ensure(k in registry and any(label in registry[k]['name'] for label in labels), k)
        ensure(row['amount_kind'] in ('none', 'tonne', 'rounded_or_approximate'), 'Quantity unit')
        ensure(row['rate_decimals'] in (0, 1, 2), 'Rate precision')


def evaluate(record, folder=None):
    check_metadata(record)
    base = calendar(record)
    total = coverage(base, 0) + coverage(calendar(record, 7), 7)
    if folder:
        save_csv(folder / '逐月观测日期.csv', base)
        save_csv(folder / '截止日可用数.csv', total)
        save_csv(folder / '周报延后七天.csv', calendar(record, 7))
    return dict(n_months=len(base), rate_timing=dict(Counter(r['timing'] for r in base)),
                unit_counts=dict(Counter(r['unit'] for r in base)), coverage=total)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    summary = evaluate(load(), args.out)
    print('series eventual by_2025_09_30 by_month_end by_day_15 by_next_month_end median_days')
    for r in summary['coverage']:
        if r['report_hold_days'] == 0:
            print(r['field'], r['eventually'], r['at_sample_end'], r['by_day_0'], r['by_day_15'],
                  r['at_next_month_end'], r['median_days'])
