"""Checked weekly blocks in the signed SMM workbook and the existing calendar."""
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
import re
from statistics import fmean

from .record import (HERE, ROOT, close, digest, doc, intake, mapped, measurement, months,
                     read, require)

SCOPE = HERE / 'weekly_link_scope.json'
PLAN = read(SCOPE)
CAT = HERE / 'early_output_sources.json'
BOOK = ROOT / 'references/trade_inventory_bridge_20261210.json'
INTAKE = ROOT / 'references/lc_phase1_intake_20261216.json'
FILES = [SCOPE, CAT, BOOK, INTAKE, doc('measurement'), doc('intake'),
         HERE.parent / 'verify_core_workbooks.py', HERE.parent / 'lc_phase1/intake.py',
         HERE.parent / 'lc_phase1/inputs.py', Path(__file__).resolve()]
DAY = timedelta(days=1)
WEEK = 7*DAY
QKEYS = ['brine_t', 'mica_t', 'spodumene_t', 'total_t']
SKEYS = ['downstream_t', 'smelter_t', 'other_t', 'stock_t']
CLOCKS = PLAN['clocks']


def exposure(base):
    from bs4 import BeautifulSoup
    catalog = {r['key']: r for r in read(CAT)}
    days = set()
    for key, spans in PLAN['holidays'].items():
        meta = catalog[key]
        path = base / '传导检验_20261220/早期产量/原件' / meta['file']
        require(digest(path) == meta['sha256'], 'Holiday notice hash')
        text = BeautifulSoup(path.read_text('utf8'), 'html.parser').get_text()
        text = re.sub(r'\s+|（.*?）', '', text)
        for start, end in spans:
            a, b = map(date.fromisoformat, [start, end])
            term = f'{a.month}月{a.day}日'
            if a < b:
                term += '至' + (f'{b.month}月' if b.month != a.month else '') + f'{b.day}日'
            require(str(a.year) == meta['observed'] and a <= b and term+'放假' in text, 'Holiday dates')
            days.update(a+DAY*i for i in range((b-a).days+1))
    return days


def seasonal(data, keys):
    table = {}
    for row in data:
        d = date.fromisoformat(row['date'])
        values = {k: float(row[k]) for k in keys+['total_minus_three']}
        require(all(values[k] > 0 for k in keys) and d not in table, 'Date / quantity')
        close(values[keys[-1]]-sum(values[k] for k in keys[:-1]), values['total_minus_three'])
        table[d] = dict(source_row=int(row['source_row']), **values)
    require(list(table) == sorted(table), 'Chronology')
    return table


def original(path, q, s, p):
    from scripts import verify_core_workbooks as core
    import openpyxl
    require(digest(path) == core.EXPECTED_HASHES['smm'] == read(BOOK)['source_workbook_sha256'],
            'Use the original SMM workbook only')
    book = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        ws = book['SMM碳酸锂周度产量库存&天数']
        lines = list(ws.iter_rows(min_row=1, max_col=22, values_only=True))
        require(lines[0][:5] == ('日期', '下游碳酸锂库存(吨)', '冶炼厂碳酸锂库存(吨)',
                                 '其他碳酸锂库存(吨)', '总计(右轴)'), 'Stock columns')
        require(lines[0][17:22] == ('日期', '盐湖产碳酸锂(吨)', '锂云母产碳酸锂(吨)',
                                    '锂辉石产碳酸锂(吨)', '总计(右轴)'), 'Output columns')
        for values, keys, idx in [(q, QKEYS, 17), (s, SKEYS, 0)]:
            for d, r in values.items():
                line = lines[r['source_row']-1]
                require(line[idx].date() == d, 'Block date')
                for i, k in enumerate(keys):
                    close(float(line[idx+1+i]), r[k])
        sheet = book[core.PRICE_SHEET]
        require(sheet['C3'].value == '碳酸锂（99.5%电池级/国产,元/吨）', 'Spot unit')
        raw = {}
        for day, val in sheet.iter_rows(min_row=4, min_col=2, max_col=3, values_only=True):
            parsed = core.observation_date(day)
            if parsed is None or not core.number(val) or val <= 0:
                continue
            d = date.fromisoformat(parsed.strftime('%Y-%m-%d'))
            if date(2020, 1, 1) <= d <= date.fromisoformat(PLAN['calendar_cutoff']):
                require(d not in raw, 'Duplicate quote')
                raw[d] = val
        require(raw == p, 'All positive in-sample quotes')
    finally:
        book.close()


def load(base, book):
    home = base / '第一阶段_产业依据与方程检验/研究复核'
    meta = read(doc('intake'))
    require(meta['source_sha256'] == digest(INTAKE, True), 'Input catalogue')
    q = seasonal(intake(home, 'weekly_production.csv'), QKEYS)
    s = seasonal(intake(home, 'lc_inventory.csv'), SKEYS)
    daily = mapped(measurement(home, 'daily_local.csv', '计算结果'), 'date')
    p = {date.fromisoformat(k): float(v['P']) for k, v in daily.items() if v['P']}
    require(len(daily) == 1397 and len(p) == 1396, 'Quote availability')
    original(book, q, s, p)
    context = mapped(intake(home, 'monthly_context.csv'), 'month')
    m = mapped(measurement(home, 'months_local.csv', '计算结果'), 'month')
    monthly = []
    for k in months(*PLAN['months']):
        vals = [v for d, v in p.items() if d.strftime('%Y-%m') == k]
        snaps = [r['total_t'] for d, r in q.items() if d.strftime('%Y-%m') == k]
        require(len(vals) == int(m[k]['P_n']) and snaps, 'Monthly support')
        close(fmean(vals), float(m[k]['P']), 1e-5)
        reported = float(context[k]['lc_output_t'])
        close(reported, float(m[k]['Q']))
        monthly.append(dict(month=k, price=fmean(vals), cpi=float(m[k]['cpi']),
                            snapshots=len(snaps), avg_week=fmean(snaps), sheet_month=reported))
    return q, s, p, monthly, exposure(base)


def quote(p, d, a, b, end):
    if d+b*DAY > end:
        return None, 0
    vals = [p[d+i*DAY] for i in range(a, b+1) if d+i*DAY in p]
    return (fmean(vals) if vals else None), len(vals)


def complete_days(p, d, mode):
    # For the point quote, test the seven-day interval ending on this same date.
    a, b = (-6, 0) if mode == 'day' else CLOCKS[mode]
    return all((dt in p) == (dt.weekday() < 5) for dt in [d+i*DAY for i in range(a, b+1)])


def inputs(q, s, p):
    dates = list(q)
    end = date.fromisoformat(PLAN['calendar_cutoff'])
    gaps = Counter((b-a).days for a, b in zip(dates, dates[1:]))
    over = q.keys() & s.keys()
    data = []
    for i, d in enumerate(dates):
        z = dict(date=d, gap=(d-dates[i-1]).days if i else None,
                 q=q[d]['total_t'], brine=q[d]['brine_t'], mica=q[d]['mica_t'],
                 spodumene=q[d]['spodumene_t'], residual=q[d]['total_minus_three'],
                 smelter=s[d]['smelter_t'] if d in s else None)
        for mode, (a, b) in CLOCKS.items():
            z[mode], z[mode+'_n'] = quote(p, d, a, b, end)
            z[mode+'_full'] = complete_days(p, d, mode)
        data.append(z)
    meta = dict(first=dates[0].isoformat(), last=dates[-1].isoformat(),
                inventory_first=min(s).isoformat(), inventory_last=max(s).isoformat(),
                n_q=len(q), n_s=len(s), n_qs=len(over), n_qsp=len(over & p.keys()),
                gap_counts={str(k): v for k, v in sorted(gaps.items())},
                off_grid=len(q)-1-gaps[7], n_quote_rows=len(p),
                q_positive_gap=sum(v['total_minus_three'] > 0 for v in q.values()),
                s_gap=sum(v['total_minus_three'] != 0 for v in s.values()),
                s_max_abs_gap=max(abs(v['total_minus_three']) for v in s.values()),
                date_counts={k: sum(r[k] is not None for r in data) for k in CLOCKS})
    return data, meta
