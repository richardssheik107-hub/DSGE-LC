"""#738. Separate measured downstream stocks, industrial use and finished products."""
import argparse
from calendar import monthrange
from hashlib import sha256
import json
from pathlib import Path
import re

from .record import (ROOT, VERIFY, digest, doc, fingerprints, intake, mapped, months, read,
                     require, rows, write_json)


REG = ROOT/'references/lc_evidence_dispatch_downstream_20261229.json'
PUBLIC = VERIFY/REG.name
BACKLOG = VERIFY/'lc_evidence_dispatch_backlog_20261229.json'
CHART = VERIFY/'lc_evidence_late_overlap_20261225.json'
STOCK = VERIFY/'lc_evidence_emp_market_20261225.json'
PLAN = VERIFY/'lc_evidence_live_plan_20261225.json'
FILES = [REG, BACKLOG, CHART, STOCK, PLAN, doc('intake'), Path(__file__).resolve()]
EVENTS = ('2024-11', '2025-08', '2025-10', '2026-03')
CALENDAR = months('2024-07', '2026-09')


def sign(value):
    return int(value > 0)-int(value < 0)


def direction(a, b):
    """Require a definite difference across both observation intervals."""
    require(a[0] <= a[1] and b[0] <= b[1], 'Ordered observation intervals')
    return int(b[0] > a[1])-int(b[1] < a[0])


def compare_days(stock, cover, use, days, radius=.05):
    """Half a tonne on each level and the given half-width in reported days."""
    require(min(stock, use) > .5 and cover > radius > 0. and 28 <= days <= 31,
            'Positive tonnes, days and calendar length')
    implied = ((stock-.5)/(cover+radius), (stock+.5)/(cover-radius))
    average = ((use-.5)/days, (use+.5)/days)
    return direction(average, implied)


def last(table):
    ordered = sorted(mapped(table, 'date').items())
    return {stamp[:7]: row for stamp, row in ordered}


def length(d):
    return monthrange(*map(int, d.split('-')))[1]


def table_row(page, key, count):
    if key == 'SMM总库存':
        page = re.sub(r'S\s*M\s*M\s*总\s*库\s*存', key, page)
    lines = [s for s in page.splitlines() if key in s]
    require(len(lines) == 1, 'Unique report table label')
    text = lines[0].split(key)[1].strip().removeprefix('吨').replace(',', '')
    values = text.split()
    require(len(values) == count and all(re.fullmatch(r'\d+(?:\.00)?', v) for v in values),
            'Exact number of printed inventory columns')
    return [int(float(v)) for v in values]


def report_pages(study, spec):
    from pypdf import PdfReader
    folder = study/'产业研报'
    index = mapped(rows(folder/'产业研报本地索引_20261227.csv'), '编号')
    pages = {}
    for key, r in spec['reports'].items():
        row = index[key]
        f = (folder/row['本地相对路径']).resolve()
        require(f.is_relative_to(folder.resolve()) and digest(f) == r['sha256'] == row['SHA256'],
                'Unmodified local research report')
        with f.open('rb') as handle:
            pdf = PdfReader(handle)
            cover = re.sub(r'\D+', '', pdf.pages[0].extract_text())
            y, m, d = map(int, r['cover'].split('-'))
            require(any(str(y)+a+b in cover for a in (str(m), f'{m:02}')
                        for b in (str(d), f'{d:02}')), 'Cover date')
            pages[key] = pdf.pages[r['page']-1].extract_text()
    return pages


def inventory(pages, old):
    # One printed table spans all three later contrasts. Neither the
    # May 2026 estimated column nor warrants enter any physical stock.
    wk = pages['F309']
    three = [table_row(wk, name, 16) for name in ('冶炼厂库存', '正极库存', '其中：其他')]
    full = table_row(wk, 'SMM总库存', 16)
    require(all(sum(terms) == total for terms, total in zip(zip(*three), full, strict=True)),
            'Three separate SMM survey lines')
    cath = dict(zip(months('2025-01', '2026-04'), three[1], strict=True))
    for d in months('2025-07', '2025-11'):
        require(old[d]['version'] == '2026-02-23' and cath[d] == int(old[d]['正极库存']),
                'Five common historical amounts across two Wukuang editions')
    line = re.search(r'SMM样本4月总库存为(\d+)吨，其中样本冶炼厂库存为(\d+)吨，样本下游库存为(\d+)吨',
                     re.sub(r'\s+', '', pages['F271']))
    require(line is not None, 'April monthly sample, not the May weekly sample')
    total, supply, downstream = map(int, line.groups())
    require(total == supply+downstream and (supply, downstream) == (three[0][-1], three[1][-1])
            and total != full[-1], 'Same two lines but different total-stock boundaries')
    separate = [table_row(pages['F312'], key, 12)
                for key in ('总库存', '冶炼厂库存', '材料厂库存', '贸易商')]
    require(separate[0][8] != sum(col[8] for col in separate[1:])
            and separate[2][10] != downstream, 'Keep February sum and April line discrepancies')
    return cath


def denominators(stock, days, use, strict):
    checks = []
    for d in sorted(set(stock) & set(days) & set(use)):
        level, coverage = stock[d], days[d]
        if level['date'] != coverage['date']:
            continue
        args = (float(level['downstream_t']), float(coverage['down_days']), float(use[d]['value']), length(d))
        checks.append((d, d in strict, compare_days(*args), compare_days(*args, radius=.5)))
    result = {}
    for label, selected in [('all', checks), ('scored', [r for r in checks if r[0] != '2025-04'])]:
        for key, series in [(label, selected), (label+'_strict', [r for r in selected if r[1]])]:
            result[key] = dict(n=len(series), overlap=sum(r[2] == 0 for r in series),
                               wide=sum(r[3] == 0 for r in series), higher=sum(r[2] > 0 for r in series))
    return result


def signature():
    return sha256(json.dumps(fingerprints(FILES), sort_keys=True).encode()).hexdigest()


def compute(study, source):
    spec = read(REG)
    require(digest(source/'details.json') == spec['backlog_details'] and
            read(source/'summary.json') == read(BACKLOG), 'Exact private #732 roster and public result')
    details = read(source/'details.json')
    require(len(details) == 20 and tuple(d for d, v in details.items()
            if v['rates']['terminal_excess_printed'] == 1.) == EVENTS, 'Four prior counterexamples')
    def local(key):
        return rows(study/'Agent/公开数据补采_20261227'/key, spec['files'][key])

    def original(name):
        return intake(study/'第一阶段_产业依据与方程检验/研究复核', name+'.csv')

    def double(prefix, fname, cert, key):
        a, b = [rows(study/(prefix+edition)/fname, read(cert)['local_sha256'][fname]) for edition in 'AB']
        require(a == b, 'Same original archive versions')
        return mapped(a, key)

    stock, coverage, finished = [last(original(k)) for k in ('lc_inventory', 'inventory_days', 'materials_stock')]
    history = mapped(original('monthly_context'), 'month')
    q = double('实据校核_20261225/排产', 'issues.csv', PLAN, 'target')
    factory = double('真实校准_20261225/市场', 'monthly.csv', STOCK, 'month')
    chart = last(rows(study/'改期与市场_20261225/后期核验A/weekly_interval.csv',
                      read(CHART)['local_sha256']['weekly_interval.csv']))
    use, strict, body = [mapped(local('05_use/'+k+'.csv'), 'date') for k in ('data','strict','public_bodies')]
    require(list(use) == months('2024-08', '2026-09') and len(strict) == 16 and
            strict == {k: v for k, v in use.items() if v['quality'] == 'strict'}, 'Expanded monthly roster')
    old = mapped(local('09_balance/latest.csv'), 'date')
    trade = mapped(local('中国碳酸锂月度进出口_202501至202611.csv'), '月份')
    monthly = inventory(report_pages(study, spec), old)
    steel = mapped(local('04_steel/weekly_check.csv'), 'date')
    title = {v['date'] for v in local('03_smm/data.csv')}
    require(len(steel) == 20 and min(steel) == '2026-07-29' and len(title) == 18 and min(title) == '2026-08-27',
            'No later weekly surveys for these windows')
    checks = {}
    for d in EVENTS:
        i = CALENDAR.index(d)
        prev, _, end = CALENDAR[i-1:i+2]
        cross = (prev, d, end)
        active = (d, end)
        for a in active:
            u, w = use[a], body[a]
            require(u['url'] == w['url'] and u['value'] == w['value'] and u['unit'] == '吨'
                    and (a in strict) == (u['published'][:7] > a and u['url_day'] == u['published'][:10]),
                    'Body index matches national monthly quantity and printed date criteria')
        first, second = [int(use[a]['value']) for a in active]
        if d == EVENTS[0]:
            older = spec['older_balance']
            require(all(old[m]['url'] == older['url'] and old[m]['sha256'] == older['sha256']
                        and old[m]['version'] == older['date'] for m in cross), 'One earlier edition')
            levels = [int(old[m]['正极库存']) for m in cross]
        else:
            levels = [monthly[m] for m in cross]
        def delta(table, field):
            if all(m in table for m in cross):
                return sign(float(table[end][field])-float(table[prev][field]))
        chart_sign = None
        if all(m in chart for m in cross):
            def bounds(m):
                return tuple(float(chart[m]['downstream_'+k]) for k in ('lo', 'hi'))
            chart_sign = direction(bounds(prev), bounds(end))
        # Illustrative cross-source remainder. Never identify it as stock,
        # shipments, title, sample coverage or a measured residual order.
        exit_proxy = sum(float(q[m]['reported']) for m in active) + float(factory[prev]['mysteel'])-float(factory[end]['mysteel'])
        imports = sum(float(trade[m]['净进口吨']) if m in trade else float(history[m]['net_calc_t']) for m in active)
        residual = exit_proxy+imports-first-second
        checks[d] = dict(end=end, quality=[use[m]['quality'] for m in active],
                         use=sign(second-first), per_day=sign(second*length(d)-first*length(end)),
                         monthly=sign(levels[2]-levels[0]), steps=[sign(b-a) for a,b in zip(levels,levels[1:])],
                         weekly=delta(stock,'downstream_t'), chart=chart_sign,
                         finished_lfp=delta(finished,'lfp_stock_t'), finished_ncm=delta(finished,'ncm_stock_t'),
                         remainder=sign(residual), expanded=any('expanded' in q[m]['flags'] for m in active))
    return dict(id=738, source=signature(), windows=checks,
                denominator=denominators(stock, coverage, use, strict))


def verify(result):
    spec = read(REG)
    require(spec['id'] == result['id'] == 738 and tuple(spec['windows']) == tuple(result['windows']) == EVENTS
            and result['source'] == signature() and set(result) == {'id','source','windows','denominator'}
            and spec['display_half'] == dict(tonnes=.5, days=.05)
            and read(BACKLOG)['all']['universal']['terminal_excess_printed'] == 4, 'Registered four pairs')
    signs = ('use','per_day','monthly','weekly','chart','finished_lfp','finished_ncm','remainder')
    for i, d in enumerate(EVENTS):
        item = result['windows'][d]
        require(set(item) == set(signs) | {'end','quality','steps','expanded'}
                and item['end'] == CALENDAR[CALENDAR.index(d)+1]
                and item['expanded'] is (i == 0) and len(item['steps']) == len(item['quality']) == 2,
                'One window with no supplier levels')
        require(item['quality'] == (['strict','date_mismatch'] if i == 0 else
                                     ['pre_month_end','date_mismatch'] if i == 3 else ['strict','strict']),
                'Retain all release flags')
        for key in signs:
            observed = i in (1, 2) if key == 'chart' else i < 2 if key in ('weekly','finished_lfp','finished_ncm') else True
            require((type(item[key]) is int and item[key] in (-1,0,1)) if observed else item[key] is None,
                    'Signs only on supported survey windows')
        require(all(type(x) is int and x in (-1,0,1) for x in item['steps'])
                and item['weekly'] in (None, item['monthly']) and item['chart'] in (None, item['monthly'])
                and item['per_day'] == item['use'] == (-1 if i == 0 else 1)
                and item['steps'] == ([-1,1], [1,1], [-1,-1], [1,-1])[i]
                and item['monthly'] == (-1 if i == 2 else 1)
                and item['remainder'] == (1 if i < 2 else -1), 'Separate survey comparisons')
    counts = result['denominator']
    require(set(counts) == {'all','all_strict','scored','scored_strict'}, 'Both calendars')
    for label, expected in zip(('all','all_strict','scored','scored_strict'),(14,10,13,9),strict=True):
        block = counts[label]
        require(set(block) == {'n','overlap','wide','higher'} and block['n'] == expected
                and all(type(v) is int and 0 <= v <= expected for v in block.values())
                and block['overlap'] == 0 <= block['wide'], 'Day denominator examples')
    return result['source']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path)
    parser.add_argument('--backlog', type=Path)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    require(bool(args.study) == bool(args.backlog) and (not args.publish or args.study), 'Both private archives')
    calculated = compute(args.study, args.backlog) if args.study else None
    if calculated:
        verify(calculated)
        if args.publish and not PUBLIC.exists():
            write_json(PUBLIC, calculated)
    saved = read(PUBLIC)
    require(calculated is None or calculated == saved, 'Same private recomputation')
    print('Reconciled local evidence' if calculated else 'Portable checks only', verify(saved))
